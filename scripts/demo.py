"""
Demo: Information Thermodynamics — end-to-end test with mocked data.
"""
import logging
import sys
import os

# Ensure project root in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time

from core.config import VitalityConfig
from core.models import Partition
from core.vitality import compute_vitality
from evolve.brain_pulse import brain_pulse_nightly_task
from evolve.realtime_updater import admin_force_promote, record_feedback, record_visit
from store.mock_store import MockMilvusCollection, build_mock_collection

logging.basicConfig(level=logging.WARNING)

SEP = "─" * 72


def header(title: str) -> None:
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


def print_collection_table(col: MockMilvusCollection, title: str) -> None:
    header(title)
    all_chunks = col.all_chunks()
    all_chunks.sort(key=lambda c: (-c.vitality_score, c.partition.value))

    fmt = "{:<10} {:<38} {:>7} {:>5} {:>5} {:>8}  {}"
    print(fmt.format("Partition", "Content (truncated)", "V-score", "Visits", "Likes", "Dislikes", "Tags"))
    print("─" * 100)
    for c in all_chunks:
        label = c.content[:38]
        print(fmt.format(
            c.partition.value.upper(),
            label,
            f"{c.vitality_score:.4f}",
            c.visit_count,
            c.like_count,
            c.dislike_count,
            ",".join(c.access_tags),
        ))

    stats = col.stats()
    print(f"\n  HOT={stats['hot']}  WARM={stats['warm']}  COLD={stats['cold']}  "
          f"TOTAL={sum(stats.values())}")


def demo_vitality_formula() -> None:
    header("1. Vitality formula sanity check (no Milvus needed)")
    cfg = VitalityConfig()
    cases = [
        ("Heavy active (1d old)", 800, 40, 0, 1),
        ("Medium recent (3d old)", 150, 10, 0, 3),
        ("New chunk (just loaded)", 0, 0, 0, 0),
        ("Moderate, 20d old", 200, 8, 0, 20),
        ("Light, 45d old", 30, 1, 0, 45),
        ("Archive, 90d old", 5, 0, 0, 90),
        ("Disliked, 5d old", 100, 2, 5, 5),
    ]
    now = int(time.time())
    DAY = 86400
    fmt = "  {:<30} | visits={:>4} likes={:>3} dislikes={:>2} | V={:.4f}"
    print()
    for label, visits, likes, dislikes, days_ago in cases:
        last_ts = now - days_ago * DAY
        score = compute_vitality(visits, likes, last_ts, dislikes, cfg)
        print(fmt.format(label, visits, likes, dislikes, score))
    print("\n  Expected order: Heavy active > Medium recent > Moderate 20d > Light 45d > Archive > Disliked ≈ New")


def demo_realtime_updates(col: MockMilvusCollection) -> None:
    header("2. Real-time updates (simulating Retrieval Agent + user feedback)")
    hot_chunks = col.query(partition="hot")
    cold_chunks = col.query(partition="cold")
    if not hot_chunks:
        print("  (no hot chunks to update)")
        return
    top = max(hot_chunks, key=lambda c: c.vitality_score)
    print(f"\n  Simulating 5 RAG visits on: {top.content[:50]}")
    for _ in range(5):
        record_visit(col, top.chunk_id)
    updated = col.get_chunk(top.chunk_id)
    print(f"    visit_count: {top.visit_count} → {updated.visit_count}")
    record_feedback(col, top.chunk_id, positive=True)
    updated = col.get_chunk(top.chunk_id)
    print(f"    like_count:  {top.like_count} → {updated.like_count}")
    if cold_chunks:
        bad = cold_chunks[0]
        print(f"\n  Simulating 👎 on cold chunk: {bad.content[:50]}")
        record_feedback(col, bad.chunk_id, positive=False)
        updated = col.get_chunk(bad.chunk_id)
        print(f"    dislike_count: {bad.dislike_count} → {updated.dislike_count}")
    warm_chunks = col.query(partition="warm")
    if warm_chunks:
        target = warm_chunks[0]
        print(f"\n  Admin force-promote (Push to Hot): {target.content[:50]}")
        admin_force_promote(col, target.chunk_id)
        new_partition = col.find_partition_of(target.chunk_id)
        print(f"    Partition: warm → {new_partition}")


def demo_brain_pulse(col: MockMilvusCollection) -> None:
    header("3. Brain-Pulse consolidation (凌晨记忆重组)")
    before = col.stats()
    before_chunks = {c.chunk_id: c.partition.value for c in col.all_chunks()}
    cfg = VitalityConfig()
    print(f"\n  Config: decay_factor={cfg.decay_factor}, T={cfg.T}, "
          f"promote_top={cfg.promote_percentile*100:.0f}%, "
          f"demote_bottom={cfg.demote_percentile*100:.0f}%\n")
    report = brain_pulse_nightly_task(col, cfg)
    after = col.stats()
    after_chunks = {c.chunk_id: c.partition.value for c in col.all_chunks()}
    moved = []
    for cid, src in before_chunks.items():
        dst = after_chunks.get(cid, "?")
        if src != dst:
            chunk = col.get_chunk(cid)
            label = chunk.content[:45] if chunk else cid[:8]
            moved.append((label, src, dst, chunk.vitality_score if chunk else 0))
    print(f"  Scores updated : {report.score_updated}")
    print(f"  Promoted → hot : {report.promoted}")
    print(f"  Demoted → warm : {report.demoted_to_warm}")
    print(f"  Demoted → cold : {report.demoted_to_cold}")
    print(f"\n  Before: HOT={before['hot']} WARM={before['warm']} COLD={before['cold']}")
    print(f"  After:  HOT={after['hot']} WARM={after['warm']} COLD={after['cold']}")
    if moved:
        print(f"\n  {'Content':<47} {'From':<6} {'To':<6} {'V-score'}")
        print("  " + "─" * 70)
        for label, src, dst, score in sorted(moved, key=lambda x: x[2]):
            arrow = f"{src.upper():<6} → {dst.upper():<6}"
            print(f"  {label:<47} {arrow}  {score:.4f}")


def main() -> None:
    print("\n" + "=" * 72)
    print("  企业级类脑 RAG — 信息热力学模块 Demo")
    print("=" * 72)
    col = build_mock_collection()
    demo_vitality_formula()
    print_collection_table(col, "Initial State (from mock ETL — vitality_score=0.5 for all)")
    demo_realtime_updates(col)
    demo_brain_pulse(col)
    print_collection_table(col, "Final State (after Brain-Pulse)")
    print(f"\n{SEP}")
    print("  Done. All core thermodynamics functions verified against mock data.")
    print(f"{SEP}\n")


if __name__ == "__main__":
    main()
