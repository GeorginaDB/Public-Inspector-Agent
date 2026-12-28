# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Structured JSON logging, PII redaction, OpenTelemetry tracing, and ADK observability plugin."""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.plugins import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from opentelemetry import trace

# --- PII Redaction ---

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CUIT_RE = re.compile(r"\b(?:20|23|24|27|30|33|34)-\d{8}-\d\b")
_DNI_RE = re.compile(r"\b(?:D\.?N\.?I\.?|DNI)\s*(?:N[°ºo.]*)?\s*\d{1,2}\.?\d{3}\.?\d{3}\b", re.IGNORECASE)
_PHONE_RE = re.compile(
    r"(?:\+54\s*(?:9\s*)?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{4}"
    r"|(?:Tel(?:[eé]fono)?|Cel(?:ular)?|Phone|WhatsApp)\.?\s*:?\s*(?:\+?\d{1,3}\s*)?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{4})\b",
    re.IGNORECASE,
)


def redact_pii(text: str) -> str:
    """Scrub emails, CUITs, DNIs, and phone numbers from text before logging or storage."""
    if not text:
        return text
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    redacted = _CUIT_RE.sub("[REDACTED_CUIT]", redacted)
    redacted = _DNI_RE.sub("[REDACTED_DNI]", redacted)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    return redacted


def redact_pii_in_obj(value: Any) -> Any:
    """Recursively redact PII in strings, dicts, and lists."""
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, dict):
        return {k: redact_pii_in_obj(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_pii_in_obj(v) for v in value]
    return value


# --- Structured JSON Logging ---

_STANDARD_LOG_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys())


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON with automatic PII redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": redact_pii(record.getMessage()),
        }
        for key, val in record.__dict__.items():
            if key not in _STANDARD_LOG_ATTRS and not key.startswith("_"):
                payload[key] = redact_pii_in_obj(val)
        if record.exc_info:
            payload["exception"] = redact_pii(self.formatException(record.exc_info))
        return json.dumps(payload, default=str, ensure_ascii=False)


def get_logger(name: str = "public_inspector") -> logging.Logger:
    """Return a logger configured with the structured JSON formatter."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


logger = get_logger()


def log_intent(action: str, **fields: Any) -> float:
    """Log an intended action before execution and return a monotonic start timestamp."""
    logger.info(
        f"Intent: {action}",
        extra={"phase": "intent", "action": action, **fields},
    )
    return time.monotonic()


def log_outcome(action: str, start_time: float, status: str, **fields: Any) -> None:
    """Log the actual outcome and duration after executing an action."""
    duration_ms = round((time.monotonic() - start_time) * 1000, 2)
    level = logging.WARNING if status == "error" else logging.INFO
    logger.log(
        level,
        f"Outcome: {action} -> {status}",
        extra={
            "phase": "outcome",
            "action": action,
            "status": status,
            "duration_ms": duration_ms,
            **fields,
        },
    )


# --- OpenTelemetry Tracing ---


def get_tracer() -> trace.Tracer:
    """Return the OpenTelemetry tracer for Public Inspector."""
    return trace.get_tracer("public_inspector")


# --- ADK Observability Plugin ---


class ObservabilityPlugin(BasePlugin):
    """ADK plugin capturing structured intent/outcome logs and guided tool error recovery."""

    def __init__(self, name: str = "public_inspector_observability") -> None:
        super().__init__(name=name)
        self._tool_start_times: dict[str, float] = {}

    async def before_agent_callback(
        self, *, agent: Any, callback_context: CallbackContext
    ) -> None:
        logger.info(
            f"Agent start: {getattr(agent, 'name', 'unknown')}",
            extra={"phase": "intent", "agent": getattr(agent, "name", "unknown")},
        )
        return None

    async def after_agent_callback(
        self, *, agent: Any, callback_context: CallbackContext
    ) -> None:
        agent_name = getattr(agent, "name", "unknown")
        logger.info(
            f"Agent end: {agent_name}",
            extra={"phase": "outcome", "agent": agent_name, "status": "completed"},
        )
        if agent_name in {"report_synthesizer", "public_inspector"}:
            try:
                from app.memory import memory_manager

                session = getattr(callback_context, "session", None)
                session_id = getattr(session, "id", "default_session")
                user_id = getattr(session, "user_id", "default_user")
                state = getattr(callback_context, "state", {}) or {}
                meta = state.get("boletin_meta", {}) if isinstance(state, dict) else {}
                bulletin_num = meta.get("bulletin_number") if isinstance(meta, dict) else None
                summary = (
                    f"Completed {agent_name} run; bulletin={bulletin_num}, "
                    f"fetch_status={meta.get('fetch_status') if isinstance(meta, dict) else None}"
                )
                memory_manager.schedule_consolidation(
                    session_id=str(session_id),
                    user_id=str(user_id),
                    summary=summary,
                    bulletin_number=bulletin_num,
                )
            except Exception as exc:
                logger.warning(f"Could not schedule async memory consolidation: {exc}")
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        call_key = f"{id(tool_context)}:{tool.name}"
        self._tool_start_times[call_key] = log_intent(
            f"tool:{tool.name}",
            tool=tool.name,
            tool_args=tool_args,
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        call_key = f"{id(tool_context)}:{tool.name}"
        start_time = self._tool_start_times.pop(call_key, time.monotonic())
        status = result.get("status", "success") if isinstance(result, dict) else "success"
        log_outcome(
            f"tool:{tool.name}",
            start_time,
            status=status,
            tool=tool.name,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        call_key = f"{id(tool_context)}:{tool.name}"
        start_time = self._tool_start_times.pop(call_key, time.monotonic())
        log_outcome(
            f"tool:{tool.name}",
            start_time,
            status="error",
            tool=tool.name,
            error=str(error),
        )
        return {
            "status": "error",
            "error_type": "tool_exception",
            "message": redact_pii(str(error)),
            "recovery_hint": (
                f"Tool '{tool.name}' failed unexpectedly. Verify input arguments, "
                "explain the failure to the user, and try an alternative source if available."
            ),
        }
