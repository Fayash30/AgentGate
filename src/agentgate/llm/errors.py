from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Literal

from pydantic import BaseModel


class ExecutionFailure(BaseModel):

    code: Literal[
        "provider_rate_limit",
        "execution_failed",
    ]

    message: str
    retry_at: datetime | None = None


def parse_retry_at(
    value: str | None,
) -> datetime | None:

    if not value:
        return None

    now = datetime.now(timezone.utc)

    try:

        if value.isdigit():
            return now + timedelta(seconds=int(value))

        date = parsedate_to_datetime(value)

        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)

        return max(now, date.astimezone(timezone.utc))

    except (ValueError, TypeError, OverflowError):
        return None


def classify_failure(exc: Exception) -> ExecutionFailure:

    current = exc
    visited = set()

    while current is not None and id(current) not in visited:

        visited.add(id(current))

        response = getattr(current, "response", None)

        if 429 in (
            getattr(current, "status_code", None),
            getattr(current, "code", None),
            getattr(response, "status_code", None),
        ):

            headers = getattr(response, "headers", None) or {}

            return ExecutionFailure(
                code="provider_rate_limit",
                message=(
                    "The LLM provider rate limit was reached. "
                    "Inspect recorded operations before "
                    "starting a new session."
                ),
                retry_at=parse_retry_at(
                    headers.get("retry-after")
                ),
            )

        current = current.__cause__ or current.__context__

    return ExecutionFailure(
        code="execution_failed",
        message=(
            "Agent execution failed. Inspect the audit log "
            "before starting a new session."
        ),
    )   