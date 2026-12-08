"""Unit tests for overdue-aware scheduler."""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scheduler import compute_schedule


def test_daily_schedule_overdue_after_downtime():
    now = datetime(2026, 12, 8, 11, 30, 0)
    info = compute_schedule(now, "2026-11-23T15:25:33", mode="daily", schedule_time="03:00")
    assert info.is_overdue is True
    assert info.seconds_until == 0.0
    assert "overdue" in info.countdown_human


def test_daily_schedule_already_ran_today():
    now = datetime(2026, 12, 8, 11, 30, 0)
    info = compute_schedule(now, "2026-12-08T03:02:10", mode="daily", schedule_time="03:00")
    assert info.is_overdue is False
    assert info.next_run == datetime(2026, 12, 9, 3, 0, 0)
    assert info.countdown_human == "in 15h 30m"


def test_daily_schedule_before_today_slot_after_yesterday_run():
    now = datetime(2026, 12, 8, 1, 0, 0)
    info = compute_schedule(now, "2026-12-07T03:05:00", mode="daily", schedule_time="03:00")
    assert info.is_overdue is False
    assert info.next_run == datetime(2026, 12, 8, 3, 0, 0)
    assert info.countdown_human == "in 2h 0m"


def test_interval_schedule_catches_up_when_overdue():
    now = datetime(2026, 12, 8, 12, 0, 0)
    info = compute_schedule(now, "2026-12-07T10:00:00", mode="interval", interval_hours=24)
    assert info.is_overdue is True


def test_interval_schedule_future_when_recent():
    now = datetime(2026, 12, 8, 12, 0, 0)
    info = compute_schedule(now, "2026-12-08T06:00:00", mode="interval", interval_hours=24)
    assert info.is_overdue is False
    assert info.next_run == datetime(2026, 12, 9, 6, 0, 0)
