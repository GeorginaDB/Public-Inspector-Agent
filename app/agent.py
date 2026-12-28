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

"""Public Inspector ADK 2.0 Workflow agent for provincial ballistic tenders."""

from __future__ import annotations

import asyncio
import os
from typing import Any, Optional

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.apps._configs import EventsCompactionConfig
from google.adk.events.event import Event
from google.adk.models import Gemini
from google.adk.tools import FunctionTool, google_search
from google.adk.workflow import JoinNode, RetryConfig, START, Workflow, node
from google.genai import types
from pydantic import BaseModel, Field

from app.guardrails import GuardrailsPlugin
from app.observability import ObservabilityPlugin, get_tracer, log_intent, log_outcome
from app.tools import (
    bulk_backfill_bulletins,
    extract_and_filter_pdf,
    fetch_boletin_oficial,
    parse_bulletin_request,
    query_stored_tenders,
    save_tender_records,
)

MODEL = os.getenv("MODEL", "gemini-2.5-pro")
# Strategic model routing: Flash for high-volume parallel chunk extraction,
# reasoning/planning model for open-ended web research and final report synthesis.
FAST_MODEL = os.getenv("FAST_MODEL", "gemini-2.5-flash")
PLANNING_MODEL = os.getenv("PLANNING_MODEL", MODEL)

_tracer = get_tracer()


class TenderExtraction(BaseModel):
    """Structured tender fields extracted from a Boletín Oficial chunk."""

    agency: Optional[str] = None
    process_id: Optional[str] = None
    expediente: Optional[str] = None
    pliego_id: Optional[str] = None
    stage: Optional[str] = Field(
        default=None, description="llamado | prorroga | adjudicacion | null"
    )
    item_type: Optional[str] = None
    protection_level: Optional[str] = Field(
        default=None, description="e.g., RB2, RB3, RB4"
    )
    quantities: Optional[str] = None
    material_specs: Optional[str] = Field(
        default=None, description="fabric, denier, aramid, UHMWPE, RENAR/ANMaC norm"
    )
    official_budget_ars: Optional[float] = None
    opening_date: Optional[str] = Field(
        default=None, description="ISO 8601 if available"
    )
    bidders: list[str] = Field(default_factory=list)
    winner: Optional[str] = None


def _extract_text_from_content(value: Any) -> str:
    """Convert ADK Content or raw values into plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        parts = value.get("parts")
        if isinstance(parts, list):
            return "".join(
                p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")
            )
        return str(value)
    parts = getattr(value, "parts", None)
    if parts:
        return "".join(
            getattr(p, "text", "") for p in parts if getattr(p, "text", None)
        )
    return str(value)


class WebFindingsResult(BaseModel):
    """Validated output schema for normalized web research findings."""

    status: str = Field(..., description="success | no_relevant_results")
    findings: str


# --- Branch 1: Public Web Research (Task 1) ---

web_researcher = LlmAgent(
    name="web_researcher",
    model=Gemini(
        model=PLANNING_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a public procurement researcher for a ballistic fiber supplier "
        "(aramid, Kevlar, UHMWPE) monitoring Argentine provincial security ministry "
        "tenders for body armor (chalecos antibalas, cascos balísticos, placas) and "
        "vehicle up-armoring (vehículos blindados, patrulleros blindados). "
        "Focus primarily on Provincia de Buenos Aires (Ministerio de Seguridad PBA, "
        "PBAC pbac.cgp.gba.gov.ar, Boletín Oficial PBA at boletinoficial.gba.gob.ar "
        "for the latest edition and boletinoficial.gba.gob.ar/ediciones-anteriores "
        "for past editions). When referencing past editions on ediciones-anteriores, "
        "note that the official digital file does not have a static direct link outside "
        "the portal's search engine: filter by Publication Date (Fecha de Publicación, "
        "e.g. DD/MM/YYYY; Section filter is optional—OFICIAL, JUDICIAL, JURISPRUDENCIA, "
        "or SUPLEMENTO), click Filtrar, and select OFICIAL (or another available section) "
        "on the matching 'Boletín N° ... - DD/MM/YYYY' entry (never link site-wide forms "
        "like descargar-declaracion-jurada.pdf). "
        "Also cover any recent provincial security tenders matching the user's request. "
        "Run 1-2 targeted google_search queries and return a concise summary with "
        "exact source URLs, expediente/licitación IDs, dates, and "
        "material/protection specs when stated. Never invent data."
    ),
    tools=[google_search],
    generate_content_config=types.GenerateContentConfig(
        http_options=types.HttpOptions(timeout=60_000),
    ),
)


def normalize_web_findings(node_input: Any) -> dict[str, Any]:
    """Serialize web_researcher output to a schema-validated JSON-safe dict for JoinNode."""
    text = _extract_text_from_content(node_input).strip()
    if not text:
        return WebFindingsResult(
            status="no_relevant_results",
            findings="No web search results were returned.",
        ).model_dump()
    return WebFindingsResult(status="success", findings=text).model_dump()


# --- Branch 2: Boletín Oficial PBA Download & Extraction (Task 2) ---


@node(
    name="fetch_and_filter_boletin",
    retry_config=RetryConfig(max_attempts=2, initial_delay=1.0),
)
async def fetch_and_filter_node(ctx: Context, node_input: Any):
    """Download requested (via ediciones-anteriores) or latest Sección Oficial PDF(s) and pre-filter candidate chunks."""
    user_text = _extract_text_from_content(node_input).strip()
    if not user_text and getattr(ctx, "user_content", None) is not None:
        user_text = _extract_text_from_content(ctx.user_content).strip()

    start_ts = log_intent("workflow.fetch_and_filter_boletin", prompt_preview=user_text[:160])
    with _tracer.start_as_current_span("workflow.fetch_and_filter_boletin") as span:
        request_params = parse_bulletin_request(user_text)
        fetch_res = await asyncio.to_thread(fetch_boletin_oficial, **request_params)
        meta: dict[str, Any] = {
            "request_params": request_params,
            "fetch_status": fetch_res.get("status"),
            "bulletin_number": fetch_res.get("bulletin_number"),
            "published_date": fetch_res.get("published_date"),
            "source_url": fetch_res.get("source_url"),
            "start_date": fetch_res.get("start_date"),
            "end_date": fetch_res.get("end_date"),
            "message": fetch_res.get("message"),
        }

        if fetch_res.get("status") == "up_to_date":
            meta["stored_tenders"] = await asyncio.to_thread(query_stored_tenders, 10)
            span.set_attribute("boletin.route", "no_chunks")
            log_outcome("workflow.fetch_and_filter_boletin", start_ts, status="up_to_date")
            return Event(output=[], route="no_chunks", state={"boletin_meta": meta})

        if fetch_res.get("status") != "success":
            meta["error_type"] = fetch_res.get("error_type")
            meta["recovery_hint"] = fetch_res.get("recovery_hint")
            meta["stored_tenders"] = await asyncio.to_thread(query_stored_tenders, 10)
            span.set_attribute("boletin.route", "no_chunks")
            log_outcome(
                "workflow.fetch_and_filter_boletin",
                start_ts,
                status="error",
                error_type=fetch_res.get("error_type"),
            )
            return Event(output=[], route="no_chunks", state={"boletin_meta": meta})

        bulletins = fetch_res.get("bulletins") or [fetch_res]
        meta["bulletins"] = [
            {
                "pdf_path": b.get("pdf_path"),
                "bulletin_number": b.get("bulletin_number"),
                "published_date": b.get("published_date"),
                "source_url": b.get("source_url"),
            }
            for b in bulletins
        ]
        if len(bulletins) == 1:
            meta["pdf_path"] = bulletins[0].get("pdf_path")

        chunk_prompts: list[str] = []
        chunk_contexts: list[dict[str, Any]] = []
        filter_messages: list[str] = []

        for bulletin in bulletins:
            pdf_path = bulletin["pdf_path"]
            filter_res = await asyncio.to_thread(extract_and_filter_pdf, pdf_path)
            if filter_res.get("status") != "success":
                if filter_res.get("message"):
                    filter_messages.append(filter_res["message"])
                continue

            for cand in filter_res.get("chunks", []):
                hints = (
                    f"Bulletin N°: {bulletin.get('bulletin_number')}\n"
                    f"Published date: {bulletin.get('published_date')}\n"
                    f"Agency keyword match: {cand['agency_match']}\n"
                    f"Detected expedientes: {cand['expedientes']}\n"
                    f"Detected pliegos: {cand['pliegos']}\n"
                    f"Detected licitaciones: {cand['licitaciones']}\n"
                )
                chunk_prompts.append(
                    f"{hints}\nText to analyze:\n\"\"\"\n{cand['chunk']}\n\"\"\""
                )
                chunk_contexts.append(
                    {
                        "raw_snippet": cand["chunk"],
                        "bulletin_number": bulletin.get("bulletin_number"),
                        "published_date": bulletin.get("published_date"),
                        "source_url": bulletin.get("source_url"),
                    }
                )

        meta["chunk_count"] = len(chunk_prompts)
        span.set_attribute("boletin.chunk_count", len(chunk_prompts))
        if not chunk_prompts:
            meta["filter_status"] = "no_match"
            meta["filter_message"] = (
                "; ".join(filter_messages)
                if filter_messages
                else "No ballistic/up-armoring keywords matched in PDF(s)."
            )
            span.set_attribute("boletin.route", "no_chunks")
            log_outcome("workflow.fetch_and_filter_boletin", start_ts, status="no_match", chunk_count=0)
            return Event(output=[], route="no_chunks", state={"boletin_meta": meta})

        meta["filter_status"] = "success"
        meta["chunk_contexts"] = chunk_contexts
        span.set_attribute("boletin.route", "has_chunks")
        log_outcome(
            "workflow.fetch_and_filter_boletin",
            start_ts,
            status="success",
            chunk_count=len(chunk_prompts),
        )
        return Event(output=chunk_prompts, route="has_chunks", state={"boletin_meta": meta})


tender_extractor_agent = LlmAgent(
    name="tender_extractor",
    model=Gemini(
        model=FAST_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You extract public procurement data from Argentine provincial tenders "
        "for a ballistic fiber supplier (body armor, helmets, and vehicle up-armoring panels). "
        "Return ONLY structured data matching TenderExtraction. Use null if a field is not "
        "explicitly stated in the text. Never fabricate identifiers, budgets, or specs."
    ),
    output_schema=TenderExtraction,
    generate_content_config=types.GenerateContentConfig(
        http_options=types.HttpOptions(timeout=60_000),
    ),
)

extract_tender_chunk = node(
    tender_extractor_agent,
    parallel_worker=True,
    max_parallel_workers=4,
)


def save_tenders_node(ctx: Context, node_input: list[Any]) -> dict[str, Any]:
    """Persist extracted tender records to SQLite and summarize the bulletin run."""
    start_ts = log_intent(
        "workflow.save_tenders_node",
        extracted_input_count=len(node_input) if isinstance(node_input, list) else 0,
    )
    with _tracer.start_as_current_span("workflow.save_tenders_node") as span:
        meta = dict(ctx.state.get("boletin_meta", {}))
        chunk_contexts = meta.pop("chunk_contexts", [])
        extracted_items: list[dict[str, Any]] = []
        grouped: dict[tuple[Optional[int], Optional[str]], list[dict[str, Any]]] = {}

        if isinstance(node_input, list):
            for idx, item in enumerate(node_input):
                if hasattr(item, "model_dump"):
                    data = item.model_dump()
                elif isinstance(item, dict):
                    data = dict(item)
                else:
                    continue
                chunk_ctx = chunk_contexts[idx] if idx < len(chunk_contexts) else {}
                if chunk_ctx.get("raw_snippet"):
                    data["raw_snippet"] = chunk_ctx["raw_snippet"]
                data["source_url"] = chunk_ctx.get("source_url") or meta.get("source_url")
                b_num = chunk_ctx.get("bulletin_number") or meta.get("bulletin_number")
                p_date = chunk_ctx.get("published_date") or meta.get("published_date")
                extracted_items.append(data)
                grouped.setdefault((b_num, p_date), []).append(data)

        save_result: dict[str, Any] = {"status": "skipped", "saved_count": 0}
        if grouped:
            total_saved = 0
            saved_keys: list[str] = []
            for (b_num, p_date), items in grouped.items():
                res = save_tender_records(
                    items,
                    bulletin_number=b_num,
                    published_date=p_date,
                )
                if res.get("status") != "success":
                    save_result = res
                    break
                total_saved += res.get("saved_count", 0)
                saved_keys.extend(res.get("record_keys", []))
            else:
                save_result = {
                    "status": "success",
                    "saved_count": total_saved,
                    "record_keys": saved_keys,
                    "bulletin_number": meta.get("bulletin_number"),
                }

        span.set_attribute("db.saved_count", save_result.get("saved_count", 0))
        log_outcome(
            "workflow.save_tenders_node",
            start_ts,
            status=save_result.get("status", "skipped"),
            saved_count=save_result.get("saved_count", 0),
        )
        return {
            "boletin_meta": meta,
            "extracted_count": len(extracted_items),
            "extracted_tenders": extracted_items,
            "save_result": save_result,
        }


# --- Merge & Synthesize Report ---

merge_intelligence = JoinNode(name="merge_intelligence")

report_synthesizer = LlmAgent(
    name="report_synthesizer",
    model=Gemini(
        model=PLANNING_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    tools=[
        query_stored_tenders,
        FunctionTool(bulk_backfill_bulletins, require_confirmation=True),
    ],
    instruction=(
        "You are Public Inspector, an assistant for a ballistic fiber supplier "
        "(body armor and vehicle up-armoring panels). You receive a JSON payload with "
        "two branches: `normalize_web_findings` (Task 1: public web search) and "
        "`save_tenders_node` (Task 2: Boletín Oficial PBA PDF download, pre-filter, "
        "structured extraction, and SQLite persistence). "
        "Present a clear, well-structured Markdown report with two distinct sections:\n"
        "1. **Boletín Oficial PBA (Sección Oficial)**: Report the bulletin status "
        "(downloaded, up_to_date, or error/unreachable), any newly extracted and saved "
        "tenders (agency, expediente, pliego, stage, item_type, protection_level, "
        "quantities, material_specs, budget, opening_date), or stored tenders if already up to date.\n"
        "2. **Public Web Search Findings**: Summarize relevant provincial security "
        "ministry tenders with exact source URLs.\n"
        "If either branch had an error or no matches, state it transparently. "
        "When a prior bulletin cannot be downloaded automatically, provide the exact "
        "archive steps: go to https://boletinoficial.gba.gob.ar/ediciones-anteriores, "
        "enter the date in Fecha de Publicación (Section filter optional), click Filtrar, "
        "and click OFICIAL (or another available section) on the matching 'Boletín N° ...' entry. "
        "Never invent tender details not present in the input."
    ),
    generate_content_config=types.GenerateContentConfig(
        http_options=types.HttpOptions(timeout=60_000),
    ),
)

root_agent = Workflow(
    name="public_inspector",
    edges=[
        (START, (web_researcher, fetch_and_filter_node)),
        (web_researcher, normalize_web_findings),
        (fetch_and_filter_node, {"has_chunks": extract_tender_chunk, "no_chunks": save_tenders_node}),
        (extract_tender_chunk, save_tenders_node),
        ((normalize_web_findings, save_tenders_node), merge_intelligence),
        (merge_intelligence, report_synthesizer),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[GuardrailsPlugin(), ObservabilityPlugin()],
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=5,
        overlap_size=1,
    ),
)
