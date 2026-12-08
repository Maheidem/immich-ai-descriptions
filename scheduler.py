"""Overdue-aware scheduler helpers for Immich AI Hub.

Supports two modes:
- "daily": run once per day at a fixed local wall-clock time (e.g. "03:00").
- "interval": run every N hours since the last completed run.

Unlike a blind `sleep(hours * 3600)` on boot, `compute_schedule()` inspects
`last_run_timestamp` so container restarts never silently reset the schedule,
and overdue runs trigger a catch-up run after a short startup grace period.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional


@dataclass
class ScheduleInfo:
    mode: str
    schedule_time: str
    interval_hours: int
    last_run: Optional[datetime]
    next_run: datetime
    is_overdue: bool
    seconds_until: float

    @property
    def countdown_human(self) -> str:
        if self.is_overdue:
            return "overdue — catch-up soon"
        secs = max(0, int(self.seconds_until))
        days, rem = divmod(secs, 86400)
        hours, rem = divmod(rem, 3600)
        mins = rem // 60
        if days > 0:
            return f"in {days}d {hours}h"
        if hours > 0:
            return f"in {hours}h {mins}m"
        if mins > 0:
            return f"in {mins}m"
        return "in <1m"


def parse_hhmm(raw: str, default: tuple[int, int] = (3, 0)) -> tuple[int, int]:
    try:
        parts = str(raw or "").strip().split(":")
        h, m = int(parts[0]), int(parts[1])
        if 0 <= h <= 23 and 0 <= m <= 59:
            return h, m
    except Exception:
        pass
    return default


def parse_iso(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.strip())
        # Normalize to naive local wall-clock if tz-aware
        if dt.tzinfo is not None:
            dt = dt.astimezone().replace(tzinfo=None)
        return dt
    except Exception:
        return None


def compute_schedule(
    now: datetime,
    last_run_raw: Optional[str],
    mode: str = "daily",
    schedule_time: str = "03:00",
    interval_hours: int = 24,
) -> ScheduleInfo:
    """Compute next scheduled run time and whether a catch-up run is overdue."""
    mode = (mode or "daily").strip().lower()
    if mode not in ("daily", "interval"):
        mode = "daily"
    interval_hours = max(1, int(interval_hours or 24))
    last_run = parse_iso(last_run_raw)

    if mode == "daily":
        hh, mm = parse_hhmm(schedule_time)
        today_slot = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if now >= today_slot:
            # Most recent scheduled slot was today at hh:mm
            most_recent_slot = today_slot
            upcoming_slot = today_slot + timedelta(days=1)
        else:
            most_recent_slot = today_slot - timedelta(days=1)
            upcoming_slot = today_slot

        # Overdue if we have never run OR last run happened before the most recent slot
        if last_run is None or last_run < most_recent_slot:
            return ScheduleInfo(
                mode=mode,
                schedule_time=f"{hh:02d}:{mm:02d}",
                interval_hours=interval_hours,
                last_run=last_run,
                next_run=most_recent_slot,
                is_overdue=True,
                seconds_until=0.0,
            )

        return ScheduleInfo(
            mode=mode,
            schedule_time=f"{hh:02d}:{mm:02d}",
            interval_hours=interval_hours,
            last_run=last_run,
            next_run=upcoming_slot,
            is_overdue=False,
            seconds_until=max(0.0, (upcoming_slot - now).total_seconds()),
        )

    # Interval mode
    if last_run is None:
        return ScheduleInfo(
            mode=mode,
            schedule_time=schedule_time,
            interval_hours=interval_hours,
            last_run=None,
            next_run=now,
            is_overdue=True,
            seconds_until=0.0,
        )

    due = last_run + timedelta(hours=interval_hours)
    if now >= due:
        return ScheduleInfo(
            mode=mode,
            schedule_time=schedule_time,
            interval_hours=interval_hours,
            last_run=last_run,
            next_run=due,
            is_overdue=True,
            seconds_until=0.0,
        )

    return ScheduleInfo(
        mode=mode,
        schedule_time=schedule_time,
        interval_hours=interval_hours,
        last_run=last_run,
        next_run=due,
        is_overdue=False,
        seconds_until=max(0.0, (due - now).total_seconds()),
    )
