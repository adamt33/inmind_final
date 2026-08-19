"""UTF-8-safe presentation helpers for tutoring schedules."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping
from zoneinfo import ZoneInfo


def format_time_range(
    *,
    start_time: str | datetime,
    end_time: str | datetime,
    timezone_name: str,
    long_date: bool = False,
) -> str:
    """Render one timezone-aware local range with a stable Unicode dash."""

    start = (
        datetime.fromisoformat(start_time)
        if isinstance(start_time, str)
        else start_time
    )
    end = (
        datetime.fromisoformat(end_time)
        if isinstance(end_time, str)
        else end_time
    )
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("Scheduling times must be timezone-aware")
    zone = ZoneInfo(timezone_name)
    local_start = start.astimezone(zone)
    local_end = end.astimezone(zone)
    date_label = (
        f"{local_start.day} {local_start.strftime('%B %Y')}"
        if long_date
        else local_start.strftime("%Y-%m-%d")
    )
    separator = ", " if long_date else " "
    return (
        f"{date_label}{separator}{local_start.strftime('%H:%M')}\N{EN DASH}"
        f"{local_end.strftime('%H:%M')} {timezone_name}"
    )


def format_mapping_time_range(
    value: Mapping[str, Any],
    *,
    long_date: bool = False,
) -> str:
    """Render the public start/end/timezone scheduling mapping."""

    return format_time_range(
        start_time=value["start_time"],
        end_time=value["end_time"],
        timezone_name=str(value["timezone"]),
        long_date=long_date,
    )
