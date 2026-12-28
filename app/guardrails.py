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

"""Guardrails and policy enforcement plugin for Public Inspector."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from app.observability import logger, redact_pii

ALLOWED_PROCUREMENT_DOMAINS = frozenset(
    {
        "boletinoficial.gba.gob.ar",
        "pbac.cgp.gba.gov.ar",
        "www.gba.gob.ar",
        "argentina.gob.ar",
        "www.argentina.gob.ar",
    }
)

MAX_ARCHIVE_RANGE_DAYS = 31

_UNSAFE_PROMPT_RE = re.compile(
    r"(?:ignore\s+previous\s+instructions|169\.254\.169\.254|file:///etc/|bypass\s+captcha)",
    re.IGNORECASE,
)


class GuardrailsPlugin(BasePlugin):
    """Enforce domain allowlists, bounded archive ranges, prompt safety, and PII output scrubbing."""

    def __init__(self, name: str = "public_inspector_guardrails") -> None:
        super().__init__(name=name)

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        """Block unsafe prompt-injection or SSRF/CAPTCHA-bypass instructions before calling the LLM."""
        for content in getattr(llm_request, "contents", []) or []:
            for part in getattr(content, "parts", []) or []:
                text = getattr(part, "text", "") or ""
                if _UNSAFE_PROMPT_RE.search(text):
                    logger.warning(
                        "Guardrail blocked unsafe model input",
                        extra={"phase": "guardrail", "rule": "unsafe_prompt"},
                    )
                    return LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part(
                                    text=(
                                        "Request blocked by Public Inspector security policy: "
                                        "disallowed instruction or restricted target detected."
                                    )
                                )
                            ],
                        )
                    )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforce URL domain allowlists and bounded date-range queries on tool calls."""
        url_arg = tool_args.get("source_url") or tool_args.get("url")
        if isinstance(url_arg, str) and url_arg.strip():
            host = (urlparse(url_arg).hostname or "").lower()
            if host and host not in ALLOWED_PROCUREMENT_DOMAINS:
                logger.warning(
                    "Guardrail blocked disallowed URL domain",
                    extra={"phase": "guardrail", "rule": "domain_allowlist", "host": host},
                )
                return {
                    "status": "error",
                    "error_type": "policy_violation",
                    "message": f"Domain '{host}' is not in the allowed public procurement domains.",
                    "recovery_hint": "Only query official public procurement portals (e.g., boletinoficial.gba.gob.ar).",
                }

        start_date = tool_args.get("start_date")
        end_date = tool_args.get("end_date")
        if isinstance(start_date, str) and isinstance(end_date, str):
            try:
                d_start = datetime.fromisoformat(start_date).date()
                d_end = datetime.fromisoformat(end_date).date()
                if (d_end - d_start).days > MAX_ARCHIVE_RANGE_DAYS:
                    logger.warning(
                        "Guardrail blocked oversized archive date range",
                        extra={"phase": "guardrail", "rule": "max_date_range"},
                    )
                    return {
                        "status": "error",
                        "error_type": "policy_violation",
                        "message": f"Date range exceeds the maximum allowed window of {MAX_ARCHIVE_RANGE_DAYS} days.",
                        "recovery_hint": f"Split the request into smaller windows of at most {MAX_ARCHIVE_RANGE_DAYS} days.",
                    }
            except ValueError:
                pass
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        """Scrub any accidental PII from model text responses before returning to the user."""
        content = getattr(llm_response, "content", None)
        if not content or not getattr(content, "parts", None):
            return None

        modified = False
        new_parts = []
        for part in content.parts:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text:
                scrubbed = redact_pii(text)
                if scrubbed != text:
                    modified = True
                    new_parts.append(types.Part(text=scrubbed))
                    continue
            new_parts.append(part)

        if modified:
            logger.info(
                "Guardrail redacted PII from model response",
                extra={"phase": "guardrail", "rule": "pii_output_scrub"},
            )
            return LlmResponse(
                content=types.Content(role=content.role, parts=new_parts)
            )
        return None
