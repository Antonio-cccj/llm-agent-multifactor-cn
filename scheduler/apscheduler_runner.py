"""APScheduler-based runner.

Schedules the orchestrator to run daily after Chinese market close (default
18:30 Asia/Shanghai).  Suitable for a single-machine workstation; production
deployments should swap in n8n / Airflow / Prefect using the workflow template
shipped under ``config/n8n/workflow.json``.
"""

from __future__ import annotations

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from agents.orchestrator import Orchestrator
from core.config import settings
from core.logger import get_logger

log = get_logger(__name__)


def build_scheduler(use_samples: bool = False) -> BlockingScheduler:
    """Wire the orchestrator into a daily cron trigger."""
    scheduler = BlockingScheduler(timezone=settings.scheduler_timezone)

    def job() -> None:
        log.info("scheduler: tick - running orchestrator")
        try:
            orch = Orchestrator(use_samples=use_samples)
            result = orch.run()
            log.info("scheduler: pipeline summary={}", result.backtest_summary)
        except Exception:
            log.exception("scheduler: pipeline crashed")

    scheduler.add_job(
        job,
        CronTrigger(
            hour=settings.scheduler_cron_hour,
            minute=settings.scheduler_cron_minute,
        ),
        id="orchestrator_daily",
        name="LLM Multi-factor daily pipeline",
        replace_existing=True,
    )
    log.info(
        "scheduler: registered orchestrator_daily | {}:{:02d} {} | use_samples={}",
        settings.scheduler_cron_hour,
        settings.scheduler_cron_minute,
        settings.scheduler_timezone,
        use_samples,
    )
    return scheduler


def start_scheduler(use_samples: bool = False) -> None:
    scheduler = build_scheduler(use_samples=use_samples)
    log.info("starting blocking scheduler - Ctrl-C to stop")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("scheduler stopped by user")


if __name__ == "__main__":
    start_scheduler()
