"""Unit tests for Public Inspector tools and ADK 2.0 Workflow graph."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from google.adk.workflow import Workflow
from google.genai import types

from app.agent import app, normalize_web_findings, root_agent
from app.tools import (
    BOLETIN_ARCHIVE_URL,
    extract_and_filter_pdf,
    fetch_boletin_oficial,
    fetch_latest_boletin_oficial,
    find_relevant_chunks,
    parse_bulletin_request,
    query_stored_tenders,
    save_tender_records,
)


def test_workflow_graph_is_adk2_workflow():
    assert isinstance(root_agent, Workflow)
    assert root_agent.name == "public_inspector"
    assert app.name == "app"


def test_normalize_web_findings():
    content = types.Content(
        role="model",
        parts=[types.Part(text="Found Licitación Pública 12/2026 on pbac.cgp.gba.gov.ar")],
    )
    res = normalize_web_findings(content)
    assert res["status"] == "success"
    assert "Licitación Pública 12/2026" in res["findings"]

    empty = normalize_web_findings(None)
    assert empty["status"] == "no_relevant_results"


def test_find_relevant_chunks_extracts_ids_and_merges():
    text = (
        "Aviso oficial. Ministerio de Seguridad de la Provincia de Buenos Aires. "
        "Expediente EX-2026-12345678-GDEBA-MSGP llama a Licitación Pública N° 45/2026 "
        "para la adquisición de chalecos antibalas RB3 con aramida y UHMWPE. "
        "Pliego PLIEG-2026-99887766-GDEBA-DCYCMSGP."
    )
    chunks = find_relevant_chunks(text, window_chars=1800)
    assert len(chunks) == 1
    assert chunks[0]["agency_match"] is True
    assert chunks[0]["expedientes"] == ["EX-2026-12345678-GDEBA-MSGP"]
    assert chunks[0]["pliegos"] == ["PLIEG-2026-99887766-GDEBA-DCYCMSGP"]
    assert len(chunks[0]["licitaciones"]) == 1


def test_extract_and_filter_pdf_failures(tmp_path: Path):
    assert extract_and_filter_pdf("")["error_type"] == "bad_input"
    assert extract_and_filter_pdf(str(tmp_path / "missing.pdf"))["error_type"] == "missing_data"

    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a valid pdf")
    assert extract_and_filter_pdf(str(bad_pdf))["error_type"] == "parse_error"


def test_save_and_query_tender_records(tmp_path: Path):
    db_file = str(tmp_path / "test_tenders.db")

    assert save_tender_records("not-a-list", db_path=db_file)["error_type"] == "bad_input"  # type: ignore[arg-type]
    assert query_stored_tenders(limit=0, db_path=db_file)["error_type"] == "bad_input"
    assert query_stored_tenders(db_path=db_file)["status"] == "no_match"

    records = [
        {
            "agency": "Ministerio de Seguridad PBA",
            "expediente": "EX-2026-11111111-GDEBA-MSGP",
            "stage": "llamado",
            "item_type": "chalecos antibalas",
            "protection_level": "RB3",
            "material_specs": "aramida / UHMWPE",
        }
    ]
    save_res = save_tender_records(
        records, bulletin_number=30385, published_date="2026-12-22", db_path=db_file
    )
    assert save_res["status"] == "success"
    assert save_res["saved_count"] == 1

    # Upsert same expediente should update without duplicating
    records[0]["stage"] = "adjudicacion"
    records[0]["winner"] = "Armaduras SA"
    save_tender_records(records, bulletin_number=30385, db_path=db_file)

    queried = query_stored_tenders(stage="adjudicacion", db_path=db_file)
    assert queried["status"] == "success"
    assert queried["count"] == 1
    assert queried["tenders"][0]["winner"] == "Armaduras SA"


def test_fetch_latest_boletin_oficial_failures_and_success(tmp_path: Path):
    assert fetch_latest_boletin_oficial(download_dir="")["error_type"] == "bad_input"

    # Unreachable error
    with patch("app.tools.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.get.side_effect = httpx.ConnectError("network down")
        res = fetch_latest_boletin_oficial(
            download_dir=str(tmp_path / "dl"),
            db_path=str(tmp_path / "db.sqlite"),
        )
        assert res["status"] == "error"
        assert res["error_type"] == "unreachable"

    # Missing PDF link
    with patch("app.tools.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        html_resp = MagicMock()
        html_resp.text = "<html><body><a href='/about'>Acerca</a></body></html>"
        html_resp.raise_for_status.return_value = None
        mock_client.get.return_value = html_resp
        res = fetch_latest_boletin_oficial(
            download_dir=str(tmp_path / "dl"),
            db_path=str(tmp_path / "db.sqlite"),
        )
        assert res["status"] == "error"
        assert res["error_type"] == "missing_data"

    # Successful download of N° 30385
    with patch("app.tools.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        html_resp = MagicMock()
        html_resp.text = (
            '<html><body><a href="/pdfs/30385_oficial.pdf">'
            "Descargar Sección Oficial N° 30385</a></body></html>"
        )
        html_resp.raise_for_status.return_value = None

        pdf_resp = MagicMock()
        pdf_resp.content = b"%PDF-1.4\n%mock"
        pdf_resp.headers = {"content-type": "application/pdf"}
        pdf_resp.raise_for_status.return_value = None

        mock_client.get.side_effect = [html_resp, pdf_resp]
        res = fetch_latest_boletin_oficial(
            download_dir=str(tmp_path / "dl"),
            db_path=str(tmp_path / "db.sqlite"),
        )
        assert res["status"] == "success"
        assert res["bulletin_number"] == 30385
        assert Path(res["pdf_path"]).is_file()


def test_parse_bulletin_request():
    assert parse_bulletin_request("Download bulletin 30385") == {"bulletin_number": 30385}
    assert parse_bulletin_request("Consultar boletín oficial N° 30384") == {
        "bulletin_number": 30384
    }
    assert parse_bulletin_request("Fetch bulletin for 2026-12-22") == {
        "date": "2026-12-22"
    }
    assert parse_bulletin_request("Descargar boletín del 22/12/2026") == {
        "date": "2026-12-22"
    }
    assert parse_bulletin_request(
        "Download bulletins from 2026-12-20 to 2026-12-24"
    ) == {"start_date": "2026-12-20", "end_date": "2026-12-24"}
    assert parse_bulletin_request("Boletines del 20/12/2026 al 24/12/2026") == {
        "start_date": "2026-12-20",
        "end_date": "2026-12-24",
    }
    assert parse_bulletin_request("Check latest ballistic tenders") == {}


def test_fetch_boletin_oficial_input_validation(tmp_path: Path):
    dl = str(tmp_path / "dl")
    db = str(tmp_path / "db.sqlite")

    assert (
        fetch_boletin_oficial(
            download_dir=dl, db_path=db, bulletin_number=30385, date="2026-12-22"
        )["error_type"]
        == "bad_input"
    )
    assert (
        fetch_boletin_oficial(
            download_dir=dl,
            db_path=db,
            date="2026-12-22",
            start_date="2026-12-20",
            end_date="2026-12-24",
        )["error_type"]
        == "bad_input"
    )
    assert (
        fetch_boletin_oficial(download_dir=dl, db_path=db, start_date="2026-12-20")[
            "error_type"
        ]
        == "bad_input"
    )
    assert (
        fetch_boletin_oficial(download_dir=dl, db_path=db, bulletin_number=0)[
            "error_type"
        ]
        == "bad_input"
    )
    assert (
        fetch_boletin_oficial(download_dir=dl, db_path=db, date="not-a-date")[
            "error_type"
        ]
        == "bad_input"
    )
    assert (
        fetch_boletin_oficial(
            download_dir=dl,
            db_path=db,
            start_date="2026-12-24",
            end_date="2026-12-20",
        )["error_type"]
        == "bad_input"
    )


def test_fetch_boletin_oficial_by_number_date_and_range(tmp_path: Path):
    archive_html = """
    <html><body>
      <table>
        <tr>
          <td>20/12/2026</td>
          <td>N° 30382</td>
          <td><a href="/pdfs/30382_oficial.pdf">Sección Oficial</a></td>
        </tr>
        <tr>
          <td>22/12/2026</td>
          <td>N° 30384</td>
          <td><a href="/pdfs/30384_oficial.pdf">Sección Oficial</a></td>
        </tr>
        <tr>
          <td>24/12/2026</td>
          <td>N° 30386</td>
          <td><a href="/pdfs/30386_oficial.pdf">Sección Oficial</a></td>
        </tr>
      </table>
    </body></html>
    """

    def make_pdf_resp(tag: bytes) -> MagicMock:
        resp = MagicMock()
        resp.content = b"%PDF-1.4\n%" + tag
        resp.headers = {"content-type": "application/pdf"}
        resp.raise_for_status.return_value = None
        return resp

    html_resp = MagicMock()
    html_resp.text = archive_html
    html_resp.raise_for_status.return_value = None

    # 1. Fetch by specific bulletin_number (even <= seeded 30384)
    with patch("app.tools.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.get.side_effect = [html_resp, make_pdf_resp(b"30382")]
        res = fetch_boletin_oficial(
            download_dir=str(tmp_path / "by_num"),
            db_path=str(tmp_path / "db1.sqlite"),
            bulletin_number=30382,
        )
        assert res["status"] == "success"
        assert res["bulletin_number"] == 30382
        assert Path(res["pdf_path"]).is_file()
        assert mock_client.get.call_args_list[0].args[0] == BOLETIN_ARCHIVE_URL

    # 2. Fetch by specific date: must ignore descargar-declaracion-jurada.pdf and pick OFICIAL
    filtered_date_html = """
    <html><body>
      <nav>
        <a href="https://tasador.boletinoficial.gba.gob.ar/">Tasador</a>
        <a href="/descargar-declaracion-jurada.pdf">Declaración Jurada</a>
      </nav>
      <div class="edition">
        <span>Boletín N° 30329 - 25/09/2026</span>
        <a href="/ediciones/30329/oficial">OFICIAL</a>
      </div>
    </body></html>
    """
    filtered_date_resp = MagicMock()
    filtered_date_resp.text = filtered_date_html
    filtered_date_resp.raise_for_status.return_value = None

    with patch("app.tools.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.get.side_effect = [filtered_date_resp, make_pdf_resp(b"30329")]
        res = fetch_boletin_oficial(
            download_dir=str(tmp_path / "by_date"),
            db_path=str(tmp_path / "db2.sqlite"),
            date="2026-09-25",
        )
        assert res["status"] == "success"
        assert res["bulletin_number"] == 30329
        assert res["published_date"] == "2026-09-25"
        assert res["source_url"].endswith("/ediciones/30329/oficial")
        assert Path(res["pdf_path"]).is_file()
        assert mock_client.get.call_args_list[0].args[0] == BOLETIN_ARCHIVE_URL
        assert mock_client.get.call_args_list[0].kwargs["params"] == {
            "q[date_gteq]": "25/09/2026",
            "q[date_lteq]": "25/09/2026",
            "button": "",
        }

    # 3. Fetch by date range (inclusive: 2026-12-21..2026-12-25 -> 30384 and 30386)
    with patch("app.tools.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.get.side_effect = [
            html_resp,
            make_pdf_resp(b"30384"),
            make_pdf_resp(b"30386"),
        ]
        res = fetch_boletin_oficial(
            download_dir=str(tmp_path / "by_range"),
            db_path=str(tmp_path / "db3.sqlite"),
            start_date="2026-12-21",
            end_date="2026-12-25",
        )
        assert res["status"] == "success"
        assert res["count"] == 2
        assert [b["bulletin_number"] for b in res["bulletins"]] == [30384, 30386]
        assert all(Path(b["pdf_path"]).is_file() for b in res["bulletins"])
        assert mock_client.get.call_args_list[0].kwargs["params"] == {
            "q[date_gteq]": "21/12/2026",
            "q[date_lteq]": "25/12/2026",
            "button": "",
        }
