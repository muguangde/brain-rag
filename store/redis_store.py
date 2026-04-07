"""
Redis 热点问答缓存层：BM25 相似问题匹配 + QA 缓存 CRUD。

缓存结构：
  - qa_cache:{qa_id}  (Hash)  单条 QA 缓存
  - qa_cache:index     (Set)   所有 qa_id 索引
  - qa_cache:version   (String) 缓存版本号（BM25 索引失效判断）
"""
import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import redis
from rank_bm25 import BM25Okapi

from core.config import QA_CACHE_TTL, REDIS_DB, REDIS_HOST, REDIS_PASSWORD, REDIS_PORT

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# jieba lazy import（首次分词时加载词典，避免启动时阻塞）
# ---------------------------------------------------------------------------
_jieba = None
_jieba_lock = threading.Lock()

_STOPWORDS = frozenset(
    "的 了 在 是 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好 "
    "自己 这 他 她 它 们 那 里 些 什么 怎么 如何 为什么 哪些 多少 是什么 怎样 "
    "吗 呢 吧 啊 呀 哦 嗯 哈 么 啦 嘛 喔 "
    "中 下 时 大 小 与 及 或 等 从 对 以 而 但 被 把 比 更 之 其 这个 那个 "
    "可以 应该 需要 能够 可能 应当 必须 已经 正在 将要 "
    "进行 通过 使用 实现 包含 属于 关于 根据 基于 针对 ".split()
)


def _tokenize(text: str) -> List[str]:
    global _jieba
    if _jieba is None:
        with _jieba_lock:
            if _jieba is None:
                import jieba as _j
                _j.setLogLevel(logging.WARNING)
                _jieba = _j
    tokens = _jieba.cut(text)
    return [t for t in tokens if t.strip() and t not in _STOPWORDS and len(t.strip()) > 0]


# ---------------------------------------------------------------------------
# Redis 单例连接池
# ---------------------------------------------------------------------------
_pool: Optional[redis.ConnectionPool] = None
_pool_lock = threading.Lock()


def get_redis_client() -> redis.Redis:
    """返回 Redis 客户端（连接池模式，进程级单例）。"""
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = redis.ConnectionPool(
                    host=REDIS_HOST,
                    port=REDIS_PORT,
                    password=REDIS_PASSWORD or None,
                    db=REDIS_DB,
                    max_connections=10,
                    socket_connect_timeout=3,
                    socket_timeout=3,
                    decode_responses=True,
                )
    return redis.Redis(connection_pool=_pool)


def redis_health_check() -> bool:
    """PING 检测 Redis 是否可用。"""
    try:
        return get_redis_client().ping()
    except Exception as e:
        logger.warning("Redis health check failed: %s", e)
        return False


# ---------------------------------------------------------------------------
# QA 缓存 CRUD
# ---------------------------------------------------------------------------
_INDEX_KEY = "qa_cache:index"
_VERSION_KEY = "qa_cache:version"


def _cache_key(qa_id: str) -> str:
    return f"qa_cache:{qa_id}"


def set_qa_cache(
    qa_id: str,
    question: str,
    answer: str,
    sources: List[dict],
    confidence: float,
    source: str = "manual",
    ttl: Optional[int] = None,
) -> None:
    """写入单条 QA 缓存（含 jieba 预分词）。"""
    r = get_redis_client()
    tokens = _tokenize(question)
    data = {
        "question": question,
        "question_tokens": json.dumps(tokens, ensure_ascii=False),
        "answer": answer,
        "sources": json.dumps(sources, ensure_ascii=False),
        "confidence": str(confidence),
        "source": source,
        "created_at": str(int(time.time())),
        "hit_count": "0",
    }
    key = _cache_key(qa_id)
    pipe = r.pipeline()
    pipe.hset(key, mapping=data)
    pipe.expire(key, ttl or QA_CACHE_TTL)
    pipe.sadd(_INDEX_KEY, qa_id)
    pipe.incr(_VERSION_KEY)
    pipe.execute()
    logger.debug("set_qa_cache: %s (tokens=%d)", qa_id, len(tokens))


def get_qa_cache(qa_id: str) -> Optional[Dict[str, Any]]:
    """读取单条缓存，返回反序列化后的 dict 或 None。"""
    r = get_redis_client()
    data = r.hgetall(_cache_key(qa_id))
    if not data:
        return None
    data["sources"] = json.loads(data.get("sources", "[]"))
    data["question_tokens"] = json.loads(data.get("question_tokens", "[]"))
    data["confidence"] = float(data.get("confidence", "0"))
    data["hit_count"] = int(data.get("hit_count", "0"))
    return data


def load_all_qa_cache() -> Dict[str, Dict[str, Any]]:
    """加载全部缓存 QA，惰性清理已过期的条目。"""
    r = get_redis_client()
    qa_ids = r.smembers(_INDEX_KEY)
    result: Dict[str, Dict[str, Any]] = {}
    stale: List[str] = []
    for qa_id in qa_ids:
        entry = get_qa_cache(qa_id)
        if entry is None:
            stale.append(qa_id)
        else:
            result[qa_id] = entry
    if stale:
        r.srem(_INDEX_KEY, *stale)
        r.incr(_VERSION_KEY)
        logger.info("load_all_qa_cache: cleaned %d stale entries", len(stale))
    return result


def incr_hit_count(qa_id: str) -> None:
    r = get_redis_client()
    r.hincrby(_cache_key(qa_id), "hit_count", 1)


def refresh_ttl(qa_id: str, ttl: Optional[int] = None) -> None:
    r = get_redis_client()
    r.expire(_cache_key(qa_id), ttl or QA_CACHE_TTL)


def delete_qa_cache(qa_id: str) -> None:
    r = get_redis_client()
    pipe = r.pipeline()
    pipe.delete(_cache_key(qa_id))
    pipe.srem(_INDEX_KEY, qa_id)
    pipe.incr(_VERSION_KEY)
    pipe.execute()


# ---------------------------------------------------------------------------
# BM25 匹配（进程内缓存，版本号变更时重建）
# ---------------------------------------------------------------------------
_bm25_cache: Dict[str, Any] = {
    "version": None,
    "bm25": None,
    "qa_ids": [],
    "qa_data": {},
    "self_scores": {},
}
_bm25_lock = threading.Lock()


def _rebuild_bm25_index() -> None:
    """从 Redis 加载全部 QA 并构建 BM25 索引，预计算每条问题的自匹配分数用于归一化。"""
    all_qa = load_all_qa_cache()
    qa_ids = list(all_qa.keys())
    corpus = [all_qa[qid]["question_tokens"] for qid in qa_ids]
    bm25 = BM25Okapi(corpus) if corpus else None

    self_scores: Dict[str, float] = {}
    if bm25 and qa_ids:
        for i, qid in enumerate(qa_ids):
            tokens = all_qa[qid]["question_tokens"]
            scores = bm25.get_scores(tokens)
            self_scores[qid] = float(scores[i])

    r = get_redis_client()
    version = r.get(_VERSION_KEY) or "0"

    _bm25_cache["version"] = version
    _bm25_cache["bm25"] = bm25
    _bm25_cache["qa_ids"] = qa_ids
    _bm25_cache["qa_data"] = all_qa
    _bm25_cache["self_scores"] = self_scores
    logger.info("BM25 index rebuilt: %d entries, version=%s", len(qa_ids), version)


def match_qa_bm25(
    query: str,
    threshold: float = 0.25,
) -> Optional[Tuple[str, str, List[dict], float, float]]:
    """
    BM25 匹配入口（归一化分数，0~1）。

    对原始 BM25 分数除以匹配到的缓存问题自匹配分，消除问题长度差异：
      normalized = raw_score / self_score[top1_qa_id]

    返回 (qa_id, answer, sources, confidence, normalized_score) 或 None。
    Redis 不可用时 graceful 降级返回 None。
    """
    try:
        r = get_redis_client()
        current_version = r.get(_VERSION_KEY) or "0"
    except Exception as e:
        logger.warning("Redis unavailable for BM25 match: %s", e)
        return None

    with _bm25_lock:
        if _bm25_cache["version"] != current_version or _bm25_cache["bm25"] is None:
            try:
                _rebuild_bm25_index()
            except Exception as e:
                logger.warning("BM25 index rebuild failed: %s", e)
                return None

    bm25 = _bm25_cache["bm25"]
    qa_ids = _bm25_cache["qa_ids"]
    qa_data = _bm25_cache["qa_data"]
    self_scores = _bm25_cache["self_scores"]

    if bm25 is None or not qa_ids:
        return None

    tokens = _tokenize(query)
    scores = bm25.get_scores(tokens)
    best_idx = scores.argmax()
    raw_score = float(scores[best_idx])

    best_qa_id = qa_ids[best_idx]
    self_score = self_scores.get(best_qa_id, 1.0)
    normalized = raw_score / self_score if self_score > 0 else 0.0

    logger.info("BM25 top1: qa_id=%s raw=%.2f self=%.2f norm=%.3f threshold=%.3f query=%s",
                best_qa_id, raw_score, self_score, normalized, threshold, query[:60])

    if normalized < threshold:
        return None

    entry = qa_data[best_qa_id]

    try:
        incr_hit_count(best_qa_id)
        refresh_ttl(best_qa_id)
    except Exception:
        pass

    return (
        best_qa_id,
        entry["answer"],
        entry["sources"],
        entry["confidence"],
        normalized,
    )
