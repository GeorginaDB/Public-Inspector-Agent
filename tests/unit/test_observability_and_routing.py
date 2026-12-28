"""Unit tests for strategic model routing, PII redaction, structured logging, and observability plugin."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.agent import (
    FAST_MODEL,
    PLANNING_MODEL,
    app,
    report_synthesizer,
    tender_extractor_agent,
    web_researcher,
)
from app.observability import JsonLogFormatter, ObservabilityPlugin, redact_pii
from app.tools import extract_and_filter_pdf, save_tender_records


def test_strategic_model_routing():
    assert tender_extractor_agent.model.model == FAST_MODEL
    assert web_researcher.model.model == PLANNING_MODEL
    assert report_synthesizer.model.model == PLANNING_MODEL
    assert FAST_MODEL != PLANNING_MODEL


def test_observability_plugin_registered_on_app():
    assert any(isinstance(p, ObservabilityPlugin) for p in app.plugins)


def test_pii_redaction_and_json_formatter():
    raw = (
        "Contacto: compras@mseg.gba.gov.ar, CUIT 30-71234567-8, "
        "DNI 28.456.789, Tel +54 11 4567-8901."
    )
    scrubbed = redact_pii(raw)
    assert "compras@mseg.gba.gov.ar" not in scrubbed
    assert "30-71234567-8" not in scrubbed
    assert "28.456.789" not in scrubbed
    assert "4567-8901" not in scrubbed
    assert "[REDACTED_EMAIL]" in scrubbed
    assert "[REDACTED_CUIT]" in scrubbed
    assert "[REDACTED_DNI]" in scrubbed
    assert "[REDACTED_PHONE]" in scrubbed

    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="public_inspector",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Processing contact compras@mseg.gba.gov.ar",
        args=(),
        exc_info=None,
    )
    record.phase = "intent"
    record.action = "test_action"
    payload = json.loads(formatter.format(record))
    assert payload["severity"] == "INFO"
    assert payload["phase"] == "intent"
    assert "[REDACTED_EMAIL]" in payload["message"]


def test_save_tender_records_redacts_pii_and_errors_have_recovery_hint(tmp_path: Path):
    err = extract_and_filter_pdf(str(tmp_path / "missing.pdf"))
    assert err["status"] == "error"
    assert err["error_type"] == "missing_data"
    assert err.get("recovery_hint")

    db_file = tmp_path / "pii_test.db"
    res = save_tender_records(
        [
            {
                "expediente": "EX-2026-00000001-GDEBA-MSGP",
                "raw_snippet": "Responsable: juan.perez@gba.gob.ar CUIT 20-12345678-9",
            }
        ],
        bulletin_number=30385,
        published_date="2026-12-22",
        db_path=str(db_file),
    )
    assert res["status"] == "success"

    conn = sqlite3.connect(db_file)
    row = conn.execute("SELECT raw_snippet FROM tenders").fetchone()
    conn.close()
    assert row is not None
    assert "juan.perez@gba.gob.ar" not in row[0]
    assert "20-12345678-9" not in row[0]
    assert "[REDACTED_EMAIL]" in row[0]
    assert "[REDACTED_CUIT]" in row[0]


@pytest.mark.asyncio
async def test_observability_plugin_intent_outcome_and_error_recovery():
    plugin = ObservabilityPlugin()
    tool = MagicMock()
    tool.name = "query_stored_tenders"
    tool_ctx = MagicMock()

    assert (
        await plugin.before_tool_callback(
            tool=tool, tool_args={"limit": 5}, tool_context=tool_ctx
        )
        is None
    )
    assert (
        await plugin.after_tool_callback(
            tool=tool, tool_args={"limit": 5}, tool_context=tool_ctx, result={"status": "success"}
        )
        is None
    )

    recovered = await plugin.on_tool_error_callback(
        tool=tool,
        tool_args={"limit": 5},
        tool_context=tool_ctx,
        error=RuntimeError("contact admin@example.com failed"),
    )
    assert recovered is not None
    assert recovered["status"] == "error"
    assert "[REDACTED_EMAIL]" in recovered["message"]
    assert recovered["recovery_hint"]
