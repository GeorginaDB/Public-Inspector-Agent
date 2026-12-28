"""Tools and deterministic procurement helpers for Public Inspector."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date as date_type, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field, ValidationError

from app.observability import get_tracer, log_intent, log_outcome, redact_pii

_tracer = get_tracer()

BOLETIN_BASE_URL = "https://boletinoficial.gba.gob.ar/"
BOLETIN_ARCHIVE_URL = "https://boletinoficial.gba.gob.ar/ediciones-anteriores"
PBAC_BASE_URL = "https://pbac.cgp.gba.gov.ar/"
DEFAULT_DB_PATH = Path("data/pba_tenders.db")

# --- 1. Filtering Rules (reused from poc/pba_tender_agent.py) ---

AGENCY_KEYWORDS = [
    r"ministerio de seguridad",
    r"jefatura de polic[ií]a",
    r"dcycms?gp",
    r"polic[ií]a de la provincia de buenos aires",
]

ITEM_KEYWORDS = [
    r"chaleco(?:s)? antibala(?:s)?",
    r"protecci[oó]n bal[ií]stica",
    r"\brb[234]\b",
    r"porta[- ]?placa(?:s)?",
    r"casco(?:s)? bal[ií]stico(?:s)?",
    r"blindaje(?:s)?",
    r"veh[ií]culo(?:s)? blindado(?:s)?",
    r"patrullero(?:s)?",
    r"panel(?:es)? bal[ií]stico(?:s)?",
    r"aramida",
    r"kevlar",
    r"uhmwpe",
    r"polietileno de ultra alto peso molecular",
]

AGENCY_RE = re.compile("|".join(AGENCY_KEYWORDS), re.IGNORECASE)
ITEM_RE = re.compile("|".join(ITEM_KEYWORDS), re.IGNORECASE)

EXPEDIENTE_RE = re.compile(r"\bEX-\d{4}-\d{6,10}-[A-Z0-9-]+\b")
PLIEGO_RE = re.compile(r"\bPLIEG-\d{4}-\d{6,10}-[A-Z0-9-]+\b")
LICITACION_RE = re.compile(
    r"(?:licitaci[oó]n\s+p[uú]blica|contrataci[oó]n\s+directa|proceso(?:\s+de\s+compra)?)\s*(?:n[°ºo.]*\s*)?[\d/-]+",
    re.IGNORECASE,
)
BULLETIN_NUM_RE = re.compile(r"(?<!\d)(3\d{4})(?!\d)")
ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
DMY_DATE_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b")
COMPACT_DATE_RE = re.compile(r"\b(20\d{2})(\d{2})(\d{2})\b")
BULLETIN_REQUEST_NUM_RE = re.compile(
    r"(?:bolet[ií]n(?:\s+oficial)?|bulletin)\s*(?:n[°ºo.]*|number|no\.?|#)?\s*(\d{4,6})(?![-/]\d)"
    r"|\bn[°º]\s*(\d{4,6})(?![-/]\d)",
    re.IGNORECASE,
)
NON_BULLETIN_PDF_RE = re.compile(
    r"declaraci[oó]n[-_]?jurada|instructivo|formulario|tarifario|reglamento|manual",
    re.IGNORECASE,
)
OFICIAL_WORD_RE = re.compile(r"\boficial\b", re.IGNORECASE)
SECTION_WORD_RE = re.compile(
    r"\b(?:oficial|judicial|jurisprudencia|suplemento)\b", re.IGNORECASE
)


@dataclass
class TenderRecord:
    record_key: str
    bulletin_number: Optional[int] = None
    published_date: Optional[str] = None
    province: str = "Buenos Aires"
    agency: Optional[str] = None
    process_id: Optional[str] = None
    expediente: Optional[str] = None
    pliego_id: Optional[str] = None
    stage: Optional[str] = None
    item_type: Optional[str] = None
    protection_level: Optional[str] = None
    quantities: Optional[str] = None
    material_specs: Optional[str] = None
    official_budget_ars: Optional[float] = None
    opening_date: Optional[str] = None
    bidders: list[str] = field(default_factory=list)
    winner: Optional[str] = None
    source_url: Optional[str] = None
    raw_snippet: str = ""
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class FetchBoletinInput(BaseModel):
    """Validated input parameters for fetching Boletín Oficial PBA PDFs."""

    download_dir: str = Field(default="data/bulletins", min_length=1)
    force: bool = False
    db_path: Optional[str] = None
    bulletin_number: Optional[int] = Field(default=None, gt=0)
    date: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class ExtractPdfInput(BaseModel):
    """Validated input parameters for extracting and filtering a bulletin PDF."""

    pdf_path: str = Field(..., min_length=1)
    window_chars: int = Field(default=1800, gt=0)


class QueryTendersInput(BaseModel):
    """Validated input parameters for querying stored tenders from SQLite."""

    limit: int = Field(default=20, gt=0, le=500)
    stage: Optional[str] = None
    db_path: Optional[str] = None


class ToolErrorResult(BaseModel):
    """Standardized error payload with recovery guidance for the LLM."""

    status: str = "error"
    error_type: str
    message: str
    recovery_hint: str


_DEFAULT_RECOVERY_HINTS = {
    "bad_input": "Verify and correct the tool arguments (e.g., date format YYYY-MM-DD, positive integers, non-empty paths) before retrying.",
    "unreachable": "The remote portal is unreachable or timed out. Report the connectivity issue and fall back to stored tenders or public web search.",
    "missing_data": "The requested bulletin or file was not found. Check the date/bulletin number or guide the user to https://boletinoficial.gba.gob.ar/ediciones-anteriores.",
    "parse_error": "The PDF could not be parsed. Verify the file is a valid PDF or re-download it.",
    "db_error": "A local SQLite error occurred. Check database file permissions and disk space.",
}


def _error_result(
    error_type: str,
    message: str,
    recovery_hint: str | None = None,
) -> dict[str, Any]:
    return ToolErrorResult(
        error_type=error_type,
        message=message,
        recovery_hint=recovery_hint or _DEFAULT_RECOVERY_HINTS.get(error_type, "Inspect the error message and adjust parameters."),
    ).model_dump()


# --- 2. SQLite State & Deduplication Store ---


def init_db(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Initialize SQLite state tables for bulletin tracking and tender records."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tenders (
            record_key TEXT PRIMARY KEY,
            bulletin_number INTEGER,
            published_date TEXT,
            agency TEXT,
            process_id TEXT,
            expediente TEXT,
            pliego_id TEXT,
            stage TEXT,
            item_type TEXT,
            protection_level TEXT,
            quantities TEXT,
            material_specs TEXT,
            official_budget_ars REAL,
            opening_date TEXT,
            bidders_json TEXT,
            winner TEXT,
            source_url TEXT,
            raw_snippet TEXT,
            updated_at TEXT
        )
        """
    )
    conn.commit()
    return conn


def get_last_bulletin(conn: sqlite3.Connection) -> int:
    """Return the last processed bulletin number (seeded at 30384)."""
    row = conn.execute(
        "SELECT value FROM meta WHERE key = 'last_bulletin_number'"
    ).fetchone()
    return int(row[0]) if row else 30384


def set_last_bulletin(conn: sqlite3.Connection, number: int) -> None:
    """Persist the latest processed bulletin number."""
    conn.execute(
        """
        INSERT INTO meta (key, value) VALUES ('last_bulletin_number', ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (str(number),),
    )
    conn.commit()


def upsert_tender(conn: sqlite3.Connection, record: TenderRecord) -> None:
    """Insert or update a tender record by record_key."""
    conn.execute(
        """
        INSERT INTO tenders (
            record_key, bulletin_number, published_date, agency, process_id,
            expediente, pliego_id, stage, item_type, protection_level,
            quantities, material_specs, official_budget_ars, opening_date,
            bidders_json, winner, source_url, raw_snippet, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(record_key) DO UPDATE SET
            stage = COALESCE(excluded.stage, tenders.stage),
            pliego_id = COALESCE(excluded.pliego_id, tenders.pliego_id),
            material_specs = COALESCE(excluded.material_specs, tenders.material_specs),
            official_budget_ars = COALESCE(excluded.official_budget_ars, tenders.official_budget_ars),
            bidders_json = CASE
                WHEN excluded.bidders_json != '[]' THEN excluded.bidders_json
                ELSE tenders.bidders_json
            END,
            winner = COALESCE(excluded.winner, tenders.winner),
            updated_at = excluded.updated_at
        """,
        (
            record.record_key,
            record.bulletin_number,
            record.published_date,
            record.agency,
            record.process_id,
            record.expediente,
            record.pliego_id,
            record.stage,
            record.item_type,
            record.protection_level,
            record.quantities,
            record.material_specs,
            record.official_budget_ars,
            record.opening_date,
            json.dumps(record.bidders, ensure_ascii=False),
            record.winner,
            record.source_url,
            record.raw_snippet[:4000],
            record.updated_at,
        ),
    )
    conn.commit()


# --- 3. Boletín Oficial Scraping & PDF Extraction ---


def _parse_date_str(value: str) -> Optional[date_type]:
    """Parse a date string in YYYY-MM-DD, DD/MM/YYYY, DD-MM-YYYY, or YYYYMMDD format."""
    cleaned = value.strip()
    if not cleaned:
        return None

    for pattern, is_dmy in (
        (ISO_DATE_RE, False),
        (DMY_DATE_RE, True),
        (COMPACT_DATE_RE, False),
    ):
        match = pattern.fullmatch(cleaned)
        if not match:
            continue
        p1, p2, p3 = (int(g) for g in match.groups())
        year, month, day = (p3, p2, p1) if is_dmy else (p1, p2, p3)
        try:
            return date_type(year, month, day)
        except ValueError:
            return None
    return None


def _extract_dates_from_text(text: str) -> list[str]:
    """Extract normalized ISO YYYY-MM-DD dates from free text in order of appearance."""
    found: list[tuple[int, int, str]] = []
    for pattern, is_dmy in (
        (ISO_DATE_RE, False),
        (DMY_DATE_RE, True),
        (COMPACT_DATE_RE, False),
    ):
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(not (end <= s or start >= e) for s, e, _ in found):
                continue
            p1, p2, p3 = (int(g) for g in match.groups())
            year, month, day = (p3, p2, p1) if is_dmy else (p1, p2, p3)
            try:
                parsed = date_type(year, month, day)
            except ValueError:
                continue
            found.append((start, end, parsed.isoformat()))

    found.sort(key=lambda item: item[0])
    return [item[2] for item in found]


def parse_bulletin_request(text: str) -> dict[str, Any]:
    """Extract bulletin_number, date, or start_date/end_date from a user prompt."""
    if not text or not text.strip():
        return {}

    num_match = BULLETIN_REQUEST_NUM_RE.search(text)
    if num_match:
        num_str = num_match.group(1) or num_match.group(2)
        if num_str:
            return {"bulletin_number": int(num_str)}

    dates = _extract_dates_from_text(text)
    if len(dates) >= 2:
        first, second = sorted(dates[:2])
        return {"start_date": first, "end_date": second}
    if len(dates) == 1:
        return {"date": dates[0]}
    return {}


def _format_dmy(d: date_type) -> str:
    """Format a date as DD/MM/YYYY for ediciones-anteriores query filters."""
    return d.strftime("%d/%m/%Y")


def _extract_oficial_pdf_candidates(
    html: str, base_url: str, require_oficial: bool = True
) -> list[dict[str, Any]]:
    """Parse boletinoficial.gba.gob.ar HTML for PDF link candidates."""
    soup = BeautifulSoup(html, "html.parser")
    candidates: list[dict[str, Any]] = []
    base_netloc = urlparse(base_url).netloc.lower()

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith("#"):
            continue
        full_url = urljoin(base_url, href)
        parsed_url = urlparse(full_url)
        if parsed_url.scheme not in ("http", "https"):
            continue
        if base_netloc and parsed_url.netloc.lower() != base_netloc:
            continue

        text = anchor.get_text(" ", strip=True)
        title = str(anchor.get("title", "")).strip()
        path_and_text = f"{text} {title} {parsed_url.path}".lower()

        if NON_BULLETIN_PDF_RE.search(path_and_text):
            continue

        has_pdf = ".pdf" in parsed_url.path.lower() or "pdf" in path_and_text
        has_oficial = bool(OFICIAL_WORD_RE.search(path_and_text))
        has_section = bool(SECTION_WORD_RE.search(path_and_text))

        if require_oficial:
            if not (has_pdf or has_oficial):
                continue
        else:
            if not (has_pdf or has_section):
                continue

        score = 0
        if has_oficial:
            score += 3
        if ".pdf" in parsed_url.path.lower():
            score += 2
        if "seccion" in path_and_text or "sección" in path_and_text:
            score += 2
        if "descargar" in path_and_text or "ver" in path_and_text:
            score += 1

        meta_text = f"{text} {title} {parsed_url.path}"
        num_match = BULLETIN_NUM_RE.search(meta_text)
        dates = _extract_dates_from_text(meta_text)

        parent = anchor.parent
        for _ in range(3):
            if (num_match and dates) or parent is None:
                break
            parent_text = parent.get_text(" ", strip=True)
            if len(parent_text) <= 400:
                if not num_match:
                    num_match = BULLETIN_NUM_RE.search(parent_text)
                if not dates:
                    dates = _extract_dates_from_text(parent_text)
            parent = parent.parent

        bulletin_num = int(num_match.group(1)) if num_match else None
        candidates.append(
            {
                "score": score,
                "url": full_url,
                "bulletin_number": bulletin_num,
                "published_date": dates[0] if dates else None,
            }
        )

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates


def _find_oficial_pdf_link(html: str, base_url: str) -> tuple[Optional[str], Optional[int]]:
    """Parse boletinoficial.gba.gob.ar HTML for the latest Sección Oficial PDF link."""
    candidates = _extract_oficial_pdf_candidates(html, base_url)
    if not candidates:
        return None, None
    best = candidates[0]
    return best["url"], best["bulletin_number"]


def _download_pdf(
    client: httpx.Client,
    pdf_url: str,
    target_dir: Path,
    bulletin_number: Optional[int],
    published_date: Optional[str],
) -> dict[str, Any]:
    """Download a single PDF URL and validate its content before writing to disk."""
    pdf_resp = client.get(pdf_url)
    pdf_resp.raise_for_status()

    content_type = pdf_resp.headers.get("content-type", "").lower()
    if "pdf" not in content_type and not pdf_resp.content.startswith(b"%PDF"):
        return {
            "status": "error",
            "error_type": "missing_data",
            "message": (
                f"Link {pdf_url} did not return a PDF document "
                f"(content-type: {content_type or 'unknown'})."
            ),
        }

    if bulletin_number is not None:
        filename = f"boletin_oficial_{bulletin_number}.pdf"
    elif published_date:
        filename = f"boletin_oficial_{published_date.replace('-', '')}.pdf"
    else:
        filename = (
            f"boletin_oficial_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.pdf"
        )

    pdf_path = target_dir / filename
    pdf_path.write_bytes(pdf_resp.content)

    return {
        "status": "success",
        "pdf_path": str(pdf_path),
        "bulletin_number": bulletin_number,
        "published_date": published_date or datetime.now(timezone.utc).date().isoformat(),
        "source_url": pdf_url,
        "bytes": len(pdf_resp.content),
    }


def _find_matching_candidates(
    client: httpx.Client,
    predicate: Callable[[dict[str, Any]], bool],
    archive_params: dict[str, Any],
    accept_unfiltered_on_archive_query: bool = False,
) -> list[dict[str, Any]]:
    """Search ediciones-anteriores using page filters (without requiring 'Sección Oficial')."""
    # 1. Query ediciones-anteriores directly with the page's filter parameters
    resp = client.get(BOLETIN_ARCHIVE_URL, params=archive_params)
    resp.raise_for_status()
    cands = _extract_oficial_pdf_candidates(
        resp.text, BOLETIN_ARCHIVE_URL, require_oficial=False
    )
    matching = [c for c in cands if predicate(c)]
    if matching:
        return matching
    if accept_unfiltered_on_archive_query and cands:
        # Server already filtered by date range; return PDFs even if date text is absent
        return [c for c in cands if c["published_date"] is None]

    # 2. Fallback to unfiltered archive page and landing page
    for url, req_oficial in ((BOLETIN_ARCHIVE_URL, False), (BOLETIN_BASE_URL, True)):
        fallback_resp = client.get(url)
        fallback_resp.raise_for_status()
        fallback_cands = _extract_oficial_pdf_candidates(
            fallback_resp.text, url, require_oficial=req_oficial
        )
        matching = [c for c in fallback_cands if predicate(c)]
        if matching:
            return matching
    return []


def fetch_boletin_oficial(
    download_dir: str = "data/bulletins",
    force: bool = False,
    db_path: str | None = None,
    bulletin_number: int | None = None,
    date: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Fetch bulletin PDF(s) from boletinoficial.gba.gob.ar.

    Uses ``https://boletinoficial.gba.gob.ar/`` for the latest Sección Oficial bulletin
    (default) and ``https://boletinoficial.gba.gob.ar/ediciones-anteriores`` with its
    date-range filter parameters (``q[date_gteq]``, ``q[date_lteq]``, ``button``) when
    searching for prior editions by ``bulletin_number``, ``date``, or ``start_date``..``end_date``.

    Args:
        download_dir: Local directory where downloaded PDFs will be saved.
        force: If True, re-download the latest bulletin even if already recorded in SQLite.
        db_path: Optional path to the SQLite database; defaults to ``data/pba_tenders.db``.
        bulletin_number: Specific bulletin number to download from the archive.
        date: Specific publication date (``YYYY-MM-DD`` or ``DD/MM/YYYY``) to download.
        start_date: Inclusive start date for a multi-day archive range query.
        end_date: Inclusive end date for a multi-day archive range query.

    Returns:
        A dict with ``status`` (``"success"``, ``"up_to_date"``, or ``"error"``),
        metadata (``pdf_path``, ``bulletin_number``, ``published_date``, ``source_url``),
        and on errors ``error_type``, ``message``, and ``recovery_hint``.
    """
    start_ts = log_intent(
        "fetch_boletin_oficial",
        bulletin_number=bulletin_number,
        date=date,
        start_date=start_date,
        end_date=end_date,
        force=force,
    )
    with _tracer.start_as_current_span("tool.fetch_boletin_oficial") as span:
        try:
            validated = FetchBoletinInput(
                download_dir=download_dir,
                force=force,
                db_path=db_path,
                bulletin_number=bulletin_number,
                date=date,
                start_date=start_date,
                end_date=end_date,
            )
        except ValidationError as exc:
            err = _error_result("bad_input", f"Invalid fetch_boletin_oficial arguments: {exc}")
            span.set_attribute("tool.status", "error")
            log_outcome("fetch_boletin_oficial", start_ts, status="error", error_type="bad_input")
            return err

        res = _fetch_boletin_oficial_impl(
            download_dir=validated.download_dir,
            force=validated.force,
            db_path=validated.db_path,
            bulletin_number=validated.bulletin_number,
            date=validated.date,
            start_date=validated.start_date,
            end_date=validated.end_date,
        )
        status = res.get("status", "unknown")
        span.set_attribute("tool.status", status)
        if res.get("bulletin_number") is not None:
            span.set_attribute("boletin.number", int(res["bulletin_number"]))
        if res.get("published_date"):
            span.set_attribute("boletin.published_date", str(res["published_date"]))
        if status == "error" and "recovery_hint" not in res:
            res["recovery_hint"] = _DEFAULT_RECOVERY_HINTS.get(
                res.get("error_type", ""), "Inspect the error message and adjust parameters."
            )
        log_outcome(
            "fetch_boletin_oficial",
            start_ts,
            status=status,
            bulletin_number=res.get("bulletin_number"),
            error_type=res.get("error_type"),
        )
        return res


def _fetch_boletin_oficial_impl(
    download_dir: str = "data/bulletins",
    force: bool = False,
    db_path: str | None = None,
    bulletin_number: int | None = None,
    date: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    if not download_dir or not download_dir.strip():
        return {
            "status": "error",
            "error_type": "bad_input",
            "message": "download_dir cannot be empty.",
        }

    has_range = start_date is not None or end_date is not None
    if bulletin_number is not None and (date is not None or has_range):
        return {
            "status": "error",
            "error_type": "bad_input",
            "message": "Specify either bulletin_number, date, or a start_date/end_date range, not multiple.",
        }
    if date is not None and has_range:
        return {
            "status": "error",
            "error_type": "bad_input",
            "message": "Cannot combine date with start_date/end_date.",
        }
    if has_range and (not start_date or not end_date):
        return {
            "status": "error",
            "error_type": "bad_input",
            "message": "Both start_date and end_date are required for a date range.",
        }
    if bulletin_number is not None and (not isinstance(bulletin_number, int) or bulletin_number <= 0):
        return {
            "status": "error",
            "error_type": "bad_input",
            "message": "bulletin_number must be a positive integer.",
        }

    parsed_date: Optional[date_type] = None
    if date is not None:
        parsed_date = _parse_date_str(date)
        if parsed_date is None:
            return {
                "status": "error",
                "error_type": "bad_input",
                "message": f"Invalid date '{date}'. Expected YYYY-MM-DD or DD/MM/YYYY.",
            }

    parsed_start: Optional[date_type] = None
    parsed_end: Optional[date_type] = None
    if has_range:
        parsed_start = _parse_date_str(start_date or "")
        parsed_end = _parse_date_str(end_date or "")
        if parsed_start is None or parsed_end is None:
            return {
                "status": "error",
                "error_type": "bad_input",
                "message": (
                    f"Invalid date range '{start_date}' to '{end_date}'. "
                    "Expected YYYY-MM-DD or DD/MM/YYYY."
                ),
            }
        if parsed_start > parsed_end:
            return {
                "status": "error",
                "error_type": "bad_input",
                "message": "start_date cannot be after end_date.",
            }

    target_dir = Path(download_dir)
    resolved_db = Path(db_path) if db_path else DEFAULT_DB_PATH

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {
            "status": "error",
            "error_type": "bad_input",
            "message": f"Cannot create download directory '{download_dir}': {exc}",
        }

    try:
        with httpx.Client(timeout=25.0, follow_redirects=True) as client:
            # Handle date range download via ediciones-anteriores filter
            if parsed_start is not None and parsed_end is not None:
                start_iso = parsed_start.isoformat()
                end_iso = parsed_end.isoformat()
                matching = _find_matching_candidates(
                    client,
                    lambda c: bool(
                        c["published_date"] and start_iso <= c["published_date"] <= end_iso
                    ),
                    {
                        "q[date_gteq]": _format_dmy(parsed_start),
                        "q[date_lteq]": _format_dmy(parsed_end),
                        "button": "",
                    },
                    accept_unfiltered_on_archive_query=True,
                )

                if not matching:
                    return {
                        "status": "error",
                        "error_type": "missing_data",
                        "message": (
                            f"Could not locate bulletin PDF links for date range "
                            f"{start_iso} to {end_iso} on {BOLETIN_ARCHIVE_URL}."
                        ),
                    }

                seen_urls: set[str] = set()
                ordered = sorted(
                    matching,
                    key=lambda c: (c["published_date"] or "", c["bulletin_number"] or 0),
                )
                downloaded: list[dict[str, Any]] = []
                for cand in ordered:
                    if cand["url"] in seen_urls:
                        continue
                    seen_urls.add(cand["url"])
                    dl = _download_pdf(
                        client,
                        cand["url"],
                        target_dir,
                        cand["bulletin_number"],
                        cand["published_date"],
                    )
                    if dl.get("status") != "success":
                        return dl
                    downloaded.append(dl)

                return {
                    "status": "success",
                    "bulletins": downloaded,
                    "count": len(downloaded),
                    "start_date": start_iso,
                    "end_date": end_iso,
                }

            # Handle specific bulletin number via ediciones-anteriores
            if bulletin_number is not None:
                matching = _find_matching_candidates(
                    client,
                    lambda c: c["bulletin_number"] == bulletin_number,
                    {"q[number_eq]": bulletin_number, "button": ""},
                )
                if not matching:
                    return {
                        "status": "error",
                        "error_type": "missing_data",
                        "message": (
                            f"Could not locate a PDF link for bulletin "
                            f"N° {bulletin_number} on {BOLETIN_ARCHIVE_URL}."
                        ),
                    }
                chosen = matching[0]
                return _download_pdf(
                    client,
                    chosen["url"],
                    target_dir,
                    chosen["bulletin_number"],
                    chosen["published_date"],
                )

            # Handle specific date via ediciones-anteriores filter
            if parsed_date is not None:
                target_iso = parsed_date.isoformat()
                dmy = _format_dmy(parsed_date)
                matching = _find_matching_candidates(
                    client,
                    lambda c: c["published_date"] == target_iso,
                    {"q[date_gteq]": dmy, "q[date_lteq]": dmy, "button": ""},
                    accept_unfiltered_on_archive_query=True,
                )
                if not matching:
                    return {
                        "status": "error",
                        "error_type": "missing_data",
                        "message": (
                            f"Could not locate a PDF link for date "
                            f"{target_iso} on {BOLETIN_ARCHIVE_URL}."
                        ),
                    }
                chosen = matching[0]
                return _download_pdf(
                    client,
                    chosen["url"],
                    target_dir,
                    chosen["bulletin_number"],
                    chosen["published_date"] or target_iso,
                )

            # Default: fetch latest bulletin from landing page
            resp = client.get(BOLETIN_BASE_URL)
            resp.raise_for_status()
            candidates = _extract_oficial_pdf_candidates(resp.text, BOLETIN_BASE_URL)
            if not candidates:
                return {
                    "status": "error",
                    "error_type": "missing_data",
                    "message": (
                        "Could not locate a Sección Oficial PDF link on "
                        f"{BOLETIN_BASE_URL}. The site may require browser rendering."
                    ),
                }

            chosen = candidates[0]
            pdf_url = chosen["url"]
            detected_num = chosen["bulletin_number"]

            conn = init_db(resolved_db)
            try:
                last_num = get_last_bulletin(conn)
            finally:
                conn.close()

            if detected_num is not None and detected_num <= last_num and not force:
                return {
                    "status": "up_to_date",
                    "bulletin_number": detected_num,
                    "last_processed_bulletin": last_num,
                    "source_url": pdf_url,
                    "message": f"Bulletin N° {detected_num} has already been processed.",
                }

            return _download_pdf(
                client, pdf_url, target_dir, detected_num, chosen["published_date"]
            )
    except httpx.HTTPError as exc:
        return {
            "status": "error",
            "error_type": "unreachable",
            "message": f"Failed to reach {BOLETIN_BASE_URL}: {exc}",
        }


def fetch_latest_boletin_oficial(
    download_dir: str = "data/bulletins",
    force: bool = False,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Fetch https://boletinoficial.gba.gob.ar/ and download the latest Sección Oficial PDF."""
    return fetch_boletin_oficial(
        download_dir=download_dir,
        force=force,
        db_path=db_path,
    )


def find_relevant_chunks(
    full_text: str, window_chars: int = 1800
) -> list[dict[str, Any]]:
    """Find passages matching ballistic/up-armoring keywords and extract IDs."""
    matches: list[dict[str, Any]] = []
    seen_spans: list[tuple[int, int]] = []

    for m in ITEM_RE.finditer(full_text):
        start = max(0, m.start() - window_chars // 2)
        end = min(len(full_text), m.end() + window_chars // 2)

        if seen_spans and start <= seen_spans[-1][1]:
            seen_spans[-1] = (seen_spans[-1][0], max(seen_spans[-1][1], end))
            continue
        seen_spans.append((start, end))

    for start, end in seen_spans:
        chunk = full_text[start:end]
        matches.append(
            {
                "agency_match": bool(AGENCY_RE.search(chunk)),
                "expedientes": sorted(set(EXPEDIENTE_RE.findall(chunk))),
                "pliegos": sorted(set(PLIEGO_RE.findall(chunk))),
                "licitaciones": sorted(set(LICITACION_RE.findall(chunk))),
                "chunk": chunk.strip(),
            }
        )
    return matches


def extract_and_filter_pdf(pdf_path: str, window_chars: int = 1800) -> dict[str, Any]:
    """Extract text from a local Sección Oficial PDF and pre-filter candidate chunks.

    Args:
        pdf_path: Local filesystem path to the downloaded PDF file.
        window_chars: Context window size (in characters) around each keyword match.

    Returns:
        A dict with ``status`` (``"success"``, ``"no_match"``, or ``"error"``),
        ``chunk_count``, ``chunks`` list, and on errors ``error_type``, ``message``,
        and ``recovery_hint``.
    """
    start_ts = log_intent("extract_and_filter_pdf", pdf_path=pdf_path, window_chars=window_chars)
    with _tracer.start_as_current_span("tool.extract_and_filter_pdf") as span:
        try:
            validated = ExtractPdfInput(pdf_path=pdf_path, window_chars=window_chars)
        except ValidationError as exc:
            span.set_attribute("tool.status", "error")
            log_outcome("extract_and_filter_pdf", start_ts, status="error", error_type="bad_input")
            return _error_result("bad_input", f"Invalid extract_and_filter_pdf arguments: {exc}")

        path = Path(validated.pdf_path)
        if not path.is_file():
            span.set_attribute("tool.status", "error")
            log_outcome("extract_and_filter_pdf", start_ts, status="error", error_type="missing_data")
            return _error_result("missing_data", f"PDF file not found: {validated.pdf_path}")

        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages = []
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                pages.append(f"\n--- PAGE {i} ---\n{text}")
            full_text = "\n".join(pages)
        except Exception as exc:
            span.set_attribute("tool.status", "error")
            log_outcome("extract_and_filter_pdf", start_ts, status="error", error_type="parse_error")
            return _error_result("parse_error", f"Failed to parse PDF '{validated.pdf_path}': {exc}")

        chunks = find_relevant_chunks(full_text, window_chars=validated.window_chars)
        span.set_attribute("pdf.chunk_count", len(chunks))
        if not chunks:
            span.set_attribute("tool.status", "no_match")
            log_outcome("extract_and_filter_pdf", start_ts, status="no_match", chunk_count=0)
            return {
                "status": "no_match",
                "chunk_count": 0,
                "chunks": [],
                "message": "No ballistic/up-armoring keywords matched in PDF.",
            }

        span.set_attribute("tool.status", "success")
        log_outcome("extract_and_filter_pdf", start_ts, status="success", chunk_count=len(chunks))
        return {
            "status": "success",
            "chunk_count": len(chunks),
            "chunks": chunks,
        }


def save_tender_records(
    records: list[dict[str, Any]],
    bulletin_number: int | None = None,
    published_date: str | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Upsert extracted tender records into SQLite and update ``last_bulletin_number``.

    Scrubs PII (emails, CUITs, DNIs, phone numbers) from ``raw_snippet`` before storage.

    Args:
        records: List of extracted tender dictionaries matching ``TenderExtraction``.
        bulletin_number: Boletín Oficial edition number associated with the records.
        published_date: Publication date in ISO ``YYYY-MM-DD`` format.
        db_path: Optional path to the SQLite database; defaults to ``data/pba_tenders.db``.

    Returns:
        A dict with ``status`` (``"success"`` or ``"error"``), ``saved_count``,
        ``record_keys``, and on errors ``error_type``, ``message``, and ``recovery_hint``.
    """
    start_ts = log_intent(
        "save_tender_records",
        record_count=len(records) if isinstance(records, list) else -1,
        bulletin_number=bulletin_number,
    )
    with _tracer.start_as_current_span("tool.save_tender_records") as span:
        if not isinstance(records, list):
            span.set_attribute("tool.status", "error")
            log_outcome("save_tender_records", start_ts, status="error", error_type="bad_input")
            return _error_result("bad_input", "records must be a list of tender dicts.")

        resolved_db = Path(db_path) if db_path else DEFAULT_DB_PATH
        try:
            conn = init_db(resolved_db)
            try:
                saved_keys: list[str] = []
                for idx, item in enumerate(records, start=1):
                    if not isinstance(item, dict):
                        span.set_attribute("tool.status", "error")
                        log_outcome("save_tender_records", start_ts, status="error", error_type="bad_input")
                        return _error_result("bad_input", f"Record at index {idx - 1} is not a dict.")
                    expediente = item.get("expediente")
                    process_id = item.get("process_id")
                    record_key = (
                        item.get("record_key")
                        or expediente
                        or process_id
                        or f"bulletin_{bulletin_number or 'unknown'}_item_{idx}"
                    )
                    record = TenderRecord(
                        record_key=record_key,
                        bulletin_number=bulletin_number,
                        published_date=published_date,
                        agency=item.get("agency"),
                        process_id=process_id,
                        expediente=expediente,
                        pliego_id=item.get("pliego_id"),
                        stage=item.get("stage"),
                        item_type=item.get("item_type"),
                        protection_level=item.get("protection_level"),
                        quantities=item.get("quantities"),
                        material_specs=item.get("material_specs"),
                        official_budget_ars=item.get("official_budget_ars"),
                        opening_date=item.get("opening_date"),
                        bidders=item.get("bidders") or [],
                        winner=item.get("winner"),
                        source_url=item.get("source_url") or BOLETIN_BASE_URL,
                        raw_snippet=redact_pii(item.get("raw_snippet", "")),
                    )
                    upsert_tender(conn, record)
                    saved_keys.append(record_key)

                if bulletin_number is not None:
                    set_last_bulletin(conn, bulletin_number)

                span.set_attribute("tool.status", "success")
                span.set_attribute("db.saved_count", len(saved_keys))
                log_outcome(
                    "save_tender_records",
                    start_ts,
                    status="success",
                    saved_count=len(saved_keys),
                    bulletin_number=bulletin_number,
                )
                return {
                    "status": "success",
                    "saved_count": len(saved_keys),
                    "record_keys": saved_keys,
                    "bulletin_number": bulletin_number,
                }
            finally:
                conn.close()
        except sqlite3.Error as exc:
            span.set_attribute("tool.status", "error")
            log_outcome("save_tender_records", start_ts, status="error", error_type="db_error")
            return _error_result("db_error", f"SQLite error while saving tender records: {exc}")


def query_stored_tenders(
    limit: int = 20,
    stage: str | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Query previously stored tenders from the local SQLite database.

    Args:
        limit: Maximum number of tender records to return (1..500).
        stage: Optional tender stage filter (e.g., ``"llamado"``, ``"prorroga"``, ``"adjudicacion"``).
        db_path: Optional path to the SQLite database; defaults to ``data/pba_tenders.db``.

    Returns:
        A dict with ``status`` (``"success"``, ``"no_match"``, or ``"error"``),
        ``count``, ``tenders`` list, and on errors ``error_type``, ``message``,
        and ``recovery_hint``.
    """
    start_ts = log_intent("query_stored_tenders", limit=limit, stage=stage)
    with _tracer.start_as_current_span("tool.query_stored_tenders") as span:
        try:
            validated = QueryTendersInput(limit=limit, stage=stage, db_path=db_path)
        except ValidationError as exc:
            span.set_attribute("tool.status", "error")
            log_outcome("query_stored_tenders", start_ts, status="error", error_type="bad_input")
            return _error_result("bad_input", f"Invalid query_stored_tenders arguments: {exc}")

        resolved_db = Path(validated.db_path) if validated.db_path else DEFAULT_DB_PATH
        if not resolved_db.exists():
            span.set_attribute("tool.status", "no_match")
            log_outcome("query_stored_tenders", start_ts, status="no_match", count=0)
            return {
                "status": "no_match",
                "tenders": [],
                "message": "No stored tenders database found yet.",
            }

        try:
            conn = sqlite3.connect(resolved_db)
            conn.row_factory = sqlite3.Row
            try:
                if validated.stage:
                    rows = conn.execute(
                        "SELECT * FROM tenders WHERE stage = ? ORDER BY updated_at DESC LIMIT ?",
                        (validated.stage, validated.limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM tenders ORDER BY updated_at DESC LIMIT ?",
                        (validated.limit,),
                    ).fetchall()

                if not rows:
                    span.set_attribute("tool.status", "no_match")
                    log_outcome("query_stored_tenders", start_ts, status="no_match", count=0)
                    return {
                        "status": "no_match",
                        "tenders": [],
                        "message": "No matching tenders found in local database.",
                    }

                span.set_attribute("tool.status", "success")
                span.set_attribute("db.query_count", len(rows))
                log_outcome("query_stored_tenders", start_ts, status="success", count=len(rows))
                return {
                    "status": "success",
                    "count": len(rows),
                    "tenders": [dict(r) for r in rows],
                }
            finally:
                conn.close()
        except sqlite3.Error as exc:
            span.set_attribute("tool.status", "error")
            log_outcome("query_stored_tenders", start_ts, status="error", error_type="db_error")
            return _error_result("db_error", f"SQLite error while querying tenders: {exc}")


def bulk_backfill_bulletins(
    start_date: str,
    end_date: str,
    force: bool = False,
    tool_context: Any = None,
) -> dict[str, Any]:
    """Run a high-stakes multi-day Boletín Oficial backfill with Human-in-the-Loop confirmation.

    Args:
        start_date: Inclusive start date in ``YYYY-MM-DD`` format.
        end_date: Inclusive end date in ``YYYY-MM-DD`` format.
        force: Whether to overwrite existing tender records for the date range.
        tool_context: ADK ToolContext used to request human confirmation before execution.

    Returns:
        A dict with ``status`` (``"pending_confirmation"``, ``"success"``, or ``"error"``)
        and the backfill summary or confirmation prompt.
    """
    confirmation = getattr(tool_context, "tool_confirmation", None) if tool_context else None
    if confirmation is None or not getattr(confirmation, "confirmed", False):
        if tool_context is not None and hasattr(tool_context, "request_confirmation"):
            tool_context.request_confirmation(
                hint=(
                    f"Confirm bulk Boletín Oficial backfill from {start_date} to {end_date} "
                    f"(force={force}). This may download multiple PDFs and update SQLite."
                ),
                payload={"start_date": start_date, "end_date": end_date, "force": force},
            )
        return {
            "status": "pending_confirmation",
            "message": (
                f"Human confirmation required before running bulk backfill "
                f"from {start_date} to {end_date} (force={force})."
            ),
        }

    return fetch_boletin_oficial(start_date=start_date, end_date=end_date, force=force)
