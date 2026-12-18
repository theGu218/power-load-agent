-- MySQL 8.0 初始化脚本：在 DBeaver（使用 root 或管理员账号）中执行
-- 作用：
--   1. 创建 power_load 数据库（utf8mb4 字符集，支持中文季节/峰谷平字段）
--   2. 创建只读账号 power_reader（专供后续 AI Agent / 查询使用，从数据库层面禁止删改）

CREATE DATABASE IF NOT EXISTS power_load
    DEFAULT CHARACTER SET utf8mb4
    DEFAULT COLLATE utf8mb4_0900_ai_ci;

-- 注意：请先把下面两处 'CHANGE_ME_READONLY_PWD' 改成你自己的只读账号密码再执行！
-- 同时创建 localhost 与 127.0.0.1，避免 Windows 下 PyMySQL 用 127.0.0.1 连接时匹配不到 localhost
CREATE USER IF NOT EXISTS 'power_reader'@'localhost'
    IDENTIFIED BY 'CHANGE_ME_READONLY_PWD';
CREATE USER IF NOT EXISTS 'power_reader'@'127.0.0.1'
    IDENTIFIED BY 'CHANGE_ME_READONLY_PWD';

-- 仅授予 power_load 库的查询与查看视图权限（不允许 INSERT/UPDATE/DELETE/DROP）
GRANT SELECT, SHOW VIEW ON power_load.* TO 'power_reader'@'localhost';
GRANT SELECT, SHOW VIEW ON power_load.* TO 'power_reader'@'127.0.0.1';

FLUSH PRIVILEGES;

-- 执行后可取消注释核对权限：
-- SHOW GRANTS FOR 'power_reader'@'127.0.0.1';
