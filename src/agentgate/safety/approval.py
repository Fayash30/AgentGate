import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict


class ApprovalRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    approval_id: str
    request_id: str
    tool_call_id: str
    tool_name: str
    arguments: dict
    risk: str
    reason: str


class ApprovalResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    approval_id: str
    decision: Literal["approve", "reject"]


def create_approval_id(
    request_id: str,
    tool_call_id: str,
    tool_name: str,
    arguments: dict,
) -> str:

    payload = {
        "request_id": request_id,
        "tool_call_id": tool_call_id,
        "tool_name": tool_name,
        "arguments": arguments,
    }

    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()