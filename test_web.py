"""Web page access and upload rules. No OpenAI calls: the evaluators are stubbed."""
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import docx
import pytest
from fastapi.testclient import TestClient

import gpt_action_api as api

AUTH = ("oit", "clave-de-prueba")


def make_docx() -> bytes:
    buffer = io.BytesIO()
    document = docx.Document()
    document.add_paragraph("Documento de proyecto de prueba.")
    document.save(buffer)
    return buffer.getvalue()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("WEB_PASSWORD", AUTH[1])
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("ILO_GPT_ACTION_API_KEY", "action-key")
    api.JOBS.clear()
    return TestClient(api.app)


def post(client, content=None, name="Proyecto%20ni%C3%B1ez.docx", auth=AUTH, **params):
    return client.post("/web/jobs", params={"kind": "quality", **params}, auth=auth,
                       content=make_docx() if content is None else content,
                       headers={"X-Filename": name} if name else {})


@pytest.mark.parametrize("method,path", [
    ("GET", "/"), ("POST", "/web/jobs?kind=quality"), ("GET", "/web/jobs/x"), ("GET", "/web/jobs/x/file")])
def test_every_web_route_needs_the_password(client, monkeypatch, method, path):
    assert client.request(method, path).status_code == 401
    assert client.request(method, path, auth=("oit", "otra")).status_code == 401
    monkeypatch.delenv("WEB_PASSWORD")
    assert client.request(method, path, auth=AUTH).status_code == 503


def test_page_opens_and_gpt_endpoints_keep_their_key(client):
    assert "Evalúe un documento" in client.get("/", auth=AUTH).text
    assert client.get("/v3/jobs/x", auth=AUTH).status_code == 401


def test_bad_uploads_are_rejected(client, monkeypatch):
    assert post(client, name="a.pdf").status_code == 400
    assert post(client, content=b"not a zip").status_code == 400
    assert post(client, name=None).status_code == 422
    assert post(client, kind="other").status_code == 422
    assert post(client, scope="abc").status_code == 400
    assert post(client, scope="9").status_code == 400
    monkeypatch.setattr(api, "WEB_MAX_BYTES", 10)
    assert post(client).status_code == 413
    assert not api.JOBS


def test_running_limit(client):
    api.JOBS.update({"a": {"status": "running"}, "b": {"status": "queued"}})
    assert post(client).status_code == 429


def test_simultaneous_uploads_respect_the_limit(client, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(api, "_run_evaluation_job", lambda *_a: release.wait(5))
    with client, ThreadPoolExecutor(5) as pool:
        codes = sorted(r.status_code for r in pool.map(lambda _: post(client), range(5)))
    release.set()
    assert codes == [200, 200, 429, 429, 429]


def test_upload_to_download_and_error_count(client, monkeypatch):
    seen = {}

    def fake(_client, criteria, text, **kwargs):
        seen.update(ids=list(criteria["ID"]), text=text, lang=kwargs["lang"])
        return []
    monkeypatch.setattr(api.v3_core, "evaluate_criteria", fake)
    monkeypatch.setattr(api.v3_core, "summarize_results", lambda _r: {"repeat_error_count": 3})
    monkeypatch.setattr(api.v3_core, "results_to_xlsx_bytes", lambda *_a: b"PKxlsx")
    job_id = post(client, scope="5", language="en").json()["job_id"]
    for _ in range(50):
        status = client.get(f"/web/jobs/{job_id}", auth=AUTH).json()
        if status["status"] == "succeeded":
            break
        time.sleep(0.05)
    assert status["status"] == "succeeded" and status["repeat_errors"] == 3
    assert status["document_name"] == "Proyecto niñez.docx"
    assert seen["ids"] and all(i.startswith("5.") for i in seen["ids"])
    assert "Documento de proyecto de prueba." in seen["text"] and seen["lang"] == "en"
    result = client.get(f"/web/jobs/{job_id}/file", auth=AUTH)
    assert result.content == b"PKxlsx" and ".xlsx" in result.headers["content-disposition"]
