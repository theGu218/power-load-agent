"""LLM 与 Embedding 客户端封装：统一读取 .env 中的 OpenAI 兼容接口配置。"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMBEDDING_MODEL = "text-embedding-v4"


def get_llm_client() -> tuple[OpenAI, str]:
    """返回 (OpenAI 客户端, 对话模型名)，缺少关键配置时抛出明确提示。"""
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()

    missing = [
        name
        for name, val in [
            ("LLM_API_KEY", api_key),
            ("LLM_BASE_URL", base_url),
            ("LLM_MODEL", model),
        ]
        if not val
    ]
    if missing:
        raise RuntimeError(f"请在根目录 .env 中配置以下环境变量：{', '.join(missing)}")

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=30.0)
    return client, model


def get_embedding_model() -> str:
    """读取 Embedding 模型名，默认 text-embedding-v4。"""
    load_dotenv(ROOT / ".env")
    return os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL
