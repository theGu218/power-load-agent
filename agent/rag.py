"""文档 RAG 模块：Markdown 按章节切块 + text-embedding-v4 向量化 + Chroma 持久化检索。

用法：
    python agent/rag.py --rebuild                  # 重建 docs/ 向量库
    python agent/rag.py "夏令时为什么不插值？"        # 测试检索 Top-3 片段
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import chromadb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.llm import get_embedding_model, get_llm_client

DOCS_DIR = ROOT / "docs"
CHROMA_DIR = ROOT / "processed" / "chroma_db"
COLLECTION_NAME = "power_load_docs"
MAX_CHUNK_CHARS = 550
CHUNK_OVERLAP = 60


def split_markdown_file(path: Path) -> list[dict[str, Any]]:
    """按 Markdown 标题（## / ###）切分文档，超长章节再按段落加轻微重叠切块。"""
    raw_text = path.read_text(encoding="utf-8")
    rel_source = path.relative_to(ROOT).as_posix()

    # 按二级/三级标题分段，保留每段所属章节名，避免切碎语义
    lines = raw_text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_section = path.stem
    current_lines: list[str] = []

    for line in lines:
        heading = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
        if heading:
            if current_lines and "\n".join(current_lines).strip():
                sections.append((current_section, current_lines))
            current_section = heading.group(2).strip()
            current_lines = [line]
        else:
            current_lines.append(line)
    if current_lines and "\n".join(current_lines).strip():
        sections.append((current_section, current_lines))

    chunks: list[dict[str, Any]] = []
    chunk_idx = 0
    for section, sec_lines in sections:
        body = "\n".join(sec_lines).strip()
        if not body:
            continue

        # 章节较短时整段保留；超长章节按空行拆段并控制上限
        if len(body) <= MAX_CHUNK_CHARS:
            sub_texts = [body]
        else:
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
            sub_texts = []
            buf = ""
            for para in paragraphs:
                if buf and len(buf) + len(para) + 2 > MAX_CHUNK_CHARS:
                    sub_texts.append(buf)
                    # 保留少量尾部重叠，防止跨块句子被腰斩
                    overlap = buf[-CHUNK_OVERLAP:] if len(buf) > CHUNK_OVERLAP else buf
                    buf = f"{overlap}\n\n{para}"
                else:
                    buf = f"{buf}\n\n{para}" if buf else para
            if buf:
                sub_texts.append(buf)

        for sub in sub_texts:
            chunk_idx += 1
            chunks.append({
                "id": f"{rel_source}::chunk_{chunk_idx}",
                "content": f"[{rel_source} > {section}]\n{sub}",
                "metadata": {
                    "source": rel_source,
                    "section": section,
                    "chunk_index": chunk_idx,
                },
            })
    return chunks


def _embed_texts(texts: list[str]) -> list[list[float]]:
    """调用 OpenAI 兼容 Embeddings API 批量生成向量（单批不超过 10 条兼容各平台限制）。"""
    client, _ = get_llm_client()
    emb_model = get_embedding_model()
    vectors: list[list[float]] = []
    batch_size = 10
    for i in range(0, len(texts), batch_size):
        resp = client.embeddings.create(model=emb_model, input=texts[i : i + batch_size])
        vectors.extend([item.embedding for item in resp.data])
    return vectors


def _get_collection() -> chromadb.Collection:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def build_index(force_rebuild: bool = False) -> int:
    """扫描 docs/*.md 切块、向量化并写入本地 Chroma 向量库，返回写入块数。"""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if force_rebuild:
        try:
            chroma_client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    if collection.count() > 0 and not force_rebuild:
        return collection.count()

    md_files = sorted(DOCS_DIR.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"在 {DOCS_DIR} 下未找到任何 Markdown 文档")

    all_chunks: list[dict[str, Any]] = []
    for path in md_files:
        all_chunks.extend(split_markdown_file(path))

    vectors = _embed_texts([c["content"] for c in all_chunks])
    collection.add(
        ids=[c["id"] for c in all_chunks],
        documents=[c["content"] for c in all_chunks],
        metadatas=[c["metadata"] for c in all_chunks],
        embeddings=vectors,
    )
    return len(all_chunks)


def search_docs(query: str, top_k: int = 3) -> dict[str, Any]:
    """在本地 Chroma 向量库中按语义检索最相关的文档片段，返回出处与相似度分数。"""
    if not query or not query.strip():
        raise ValueError("检索关键词不能为空")
    top_k = max(1, min(int(top_k), 6))

    # 首次调用时若向量库为空，自动构建索引
    collection = _get_collection()
    if collection.count() == 0:
        build_index(force_rebuild=False)
        collection = _get_collection()

    query_vec = _embed_texts([query.strip()])[0]
    n_results = min(top_k, collection.count())
    res = collection.query(
        query_embeddings=[query_vec],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    hits = []
    for doc, meta, dist in zip(docs, metas, dists):
        # Chroma cosine 距离 = 1 - 余弦相似度
        similarity = round(float(1.0 - dist), 4)
        hits.append({
            "source": meta["source"],
            "section": meta["section"],
            "score": similarity,
            "content": doc,
        })
    return {"query": query.strip(), "hit_count": len(hits), "hits": hits}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Chroma 文档 RAG 建库与检索测试")
    ap.add_argument("query", nargs="?", help="测试检索的问题")
    ap.add_argument("--rebuild", action="store_true", help="强制重建向量库")
    ap.add_argument("--top-k", type=int, default=3, help="返回片段数")
    args = ap.parse_args()

    if args.rebuild or not args.query:
        n = build_index(force_rebuild=args.rebuild)
        print(f"Chroma 向量库就绪：{CHROMA_DIR}，共 {n} 个文档块。")
    if args.query:
        result = search_docs(args.query, top_k=args.top_k)
        for idx, hit in enumerate(result["hits"], 1):
            print(f"\n--- Top {idx} | {hit['source']} > {hit['section']} | score={hit['score']} ---")
            print(hit["content"])
