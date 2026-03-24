"""
日志配置：写入 logs/ 目录，同时在控制台输出。
在 api/main.py 或应用入口调用 setup_logging() 初始化。
"""
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_DIR = os.environ.get("LOG_DIR", "logs")
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()


def setup_logging(log_dir: str = None, level: str = None) -> None:
    """
    配置全局日志：logs/brain_rag.log 轮转，控制台输出。
    """
    log_dir = log_dir or LOG_DIR
    level = getattr(logging, (level or LOG_LEVEL), logging.INFO)

    path = Path(log_dir)
    path.mkdir(parents=True, exist_ok=True)
    log_file = path / "brain_rag.log"

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)

    # 避免重复添加 handler（uvicorn reload 时可能多次调用）
    for h in list(root.handlers):
        if isinstance(h, RotatingFileHandler) and getattr(h, "baseFilename", "").endswith("brain_rag.log"):
            return  # 已配置过
    fh = RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5,
        encoding="utf-8",
    )
    fh.setLevel(level)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(fmt)
    root.addHandler(ch)
