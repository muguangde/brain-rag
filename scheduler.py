"""
Brain-Pulse scheduler: run nightly at 02:00.
"""
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.config import VitalityConfig
from evolve.brain_pulse import brain_pulse_nightly_task

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_brain_pulse(use_mock: bool = True):
    """Run Brain-Pulse. Set use_mock=False for production Milvus."""
    if use_mock:
        from store.mock_store import MockMilvusCollection, build_mock_collection
        col = build_mock_collection()
    else:
        try:
            from store.milvus_store import MilvusCollection
            col = MilvusCollection()
        except Exception as e:
            logger.error("Milvus not available: %s", e)
            sys.exit(1)

    config = VitalityConfig()
    report = brain_pulse_nightly_task(col, config)
    logger.info("Brain-Pulse complete: %s", report.partition_snapshot)
    return report


def schedule_daily(hour: int = 2, minute: int = 0):
    """Schedule Brain-Pulse daily at hour:minute (default 02:00)."""
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.cron import CronTrigger
    except ImportError:
        logger.warning("APScheduler not installed. Use crontab: 0 2 * * * cd /path && python scheduler.py")
        return

    sched = BlockingScheduler()
    sched.add_job(
        lambda: run_brain_pulse(use_mock=os.environ.get("BRAIN_PULSE_USE_MOCK", "1") == "1"),
        CronTrigger(hour=hour, minute=minute),
        id="brain_pulse",
    )
    logger.info("Scheduler: Brain-Pulse at %02d:%02d daily", hour, minute)
    sched.start()


if __name__ == "__main__":
    use_mock = os.environ.get("BRAIN_PULSE_USE_MOCK", "1") == "1"
    if len(sys.argv) > 1 and sys.argv[1] == "--schedule":
        schedule_daily()
    else:
        run_brain_pulse(use_mock=use_mock)
