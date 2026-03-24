"""Shared API state：全局 MilvusCollection 单例。"""
import logging

logger = logging.getLogger(__name__)

_collection = None


def get_collection():
    global _collection
    if _collection is None:
        from store.milvus_store import MilvusCollection
        _collection = MilvusCollection()
        logger.info("MilvusCollection 初始化完成")
    return _collection


def set_collection(col):
    global _collection
    _collection = col
