"""Tests for ctxfeed.models — v0.2 retry + structured ModelAPIError.

Covers fix-api-transient-errors:
- A terminal 401 raises ModelAPIError (status_code=401, model name, body) — no
  raw httpx traceback escapes.
- A transient 429 is retried with backoff and the subsequent 200 returns the
  content.
- A network-level httpx error is retried once then surfaced as ModelAPIError.
- Dry-run mode is unchanged (returns the deterministic mock, no httpx).
The httpx.Client and time.sleep are faked so no network/sleep happens.
"""

from __future__ import annotations

import pytest

from ctxfeed import models
from ctxfeed.models import (
    BaseChatClient,
    ChatMessage,
    ModelAPIError,
    ModelConfig,
    ModelResponse,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _FakeResp:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json payload")
        return self._payload


class _FakeClient:
    """Fake httpx.Client context manager that yields queued responses."""

    def __init__(self, responses: list[_FakeResp]):
        self._responses = list(responses)
        self.posts: list = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None):
        self.posts.append((url, json, headers))
        if not self._responses:
            raise AssertionError("no queued fake response")
        return self._responses.pop(0)


def _ok_payload(content: str = "answer") -> dict:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    }


def _live_client(model: str = "glm-5.2") -> BaseChatClient:
    """A client with a non-empty api_key (so NOT dry-run) for live-call tests."""
    cfg = ModelConfig(api_key="k-test", api_base="https://example.test/v1", model=model)
    return BaseChatClient(cfg)


def _patch_httpx(monkeypatch, responses: list[_FakeResp]) -> _FakeClient:
    fake = _FakeClient(responses)
    # _call does `with httpx.Client(...) as client` — patch the module-level ref.
    monkeypatch.setattr(models.httpx, "Client", lambda **kw: fake)
    # Avoid real sleeping during backoff.
    monkeypatch.setattr(models.time, "sleep", lambda _s: None)
    return fake


# ---------------------------------------------------------------------------
# fix-api-transient-errors
# ---------------------------------------------------------------------------

def test_terminal_401_raises_model_api_error(monkeypatch):
    fake = _patch_httpx(monkeypatch, [_FakeResp(401, text="unauthorized")])
    client = _live_client()
    with pytest.raises(ModelAPIError) as ei:
        client.ingest("prompt")
    err = ei.value
    assert err.status_code == 401
    assert err.model == "glm-5.2"
    assert "unauthorized" in err.body
    # Only one attempt — 401 is terminal (not retried).
    assert len(fake.posts) == 1


def test_retry_on_429_then_success(monkeypatch):
    fake = _patch_httpx(
        monkeypatch,
        [
            _FakeResp(429, text="rate limited"),
            _FakeResp(200, payload=_ok_payload("the-answer")),
        ],
    )
    client = _live_client()
    resp = client.query("prompt", "where is auth?")
    assert isinstance(resp, ModelResponse)
    assert resp.content == "the-answer"
    assert resp.dry_run is False
    # Two attempts: first 429 (retried), then 200.
    assert len(fake.posts) == 2


def test_retry_exhausted_on_repeated_429(monkeypatch):
    fake = _patch_httpx(
        monkeypatch,
        [_FakeResp(429, text="rate limited") for _ in range(3)],
    )
    client = _live_client()
    with pytest.raises(ModelAPIError) as ei:
        client.ingest("prompt")
    err = ei.value
    assert err.status_code == 429
    assert "3 attempts" in str(err)
    assert len(fake.posts) == 3  # MAX_ATTEMPTS


def test_500_is_retried(monkeypatch):
    fake = _patch_httpx(
        monkeypatch,
        [
            _FakeResp(503, text="bad gateway"),
            _FakeResp(200, payload=_ok_payload("ok")),
        ],
    )
    client = _live_client()
    resp = client.query("prompt", "q")
    assert resp.content == "ok"
    assert len(fake.posts) == 2


def test_network_error_retried_then_surfaced(monkeypatch):
    import httpx as _real_httpx

    class _BoomClient(_FakeClient):
        def post(self, url, json=None, headers=None):
            self.posts.append((url, json, headers))
            raise _real_httpx.ConnectError("boom", request=None)

    fake = _BoomClient([])
    monkeypatch.setattr(models.httpx, "Client", lambda **kw: fake)
    monkeypatch.setattr(models.time, "sleep", lambda _s: None)
    client = _live_client()
    with pytest.raises(ModelAPIError) as ei:
        client.ingest("prompt")
    assert "API request failed" in str(ei.value)
    assert len(fake.posts) == 3  # retried up to MAX_ATTEMPTS


# ---------------------------------------------------------------------------
# dry-run unchanged
# ---------------------------------------------------------------------------

def test_dry_run_unchanged_no_httpx(monkeypatch):
    """Dry-run mode (no api_key) must not touch httpx (regression guard)."""
    client = BaseChatClient(ModelConfig(api_key="", model="glm-5.2"))
    # If dry-run ever called httpx, this would explode.
    monkeypatch.setattr(
        models.httpx, "Client", lambda **kw: pytest.fail("dry-run must not use httpx")
    )
    resp = client.query("prompt", "where is auth?")
    assert resp.dry_run is True
    assert "[dry-run" in resp.content


def test_model_api_error_attributes():
    err = ModelAPIError("boom", status_code=502, model="deepseek-chat", body="upstream")
    assert err.status_code == 502
    assert err.model == "deepseek-chat"
    assert err.body == "upstream"


# ---------------------------------------------------------------------------
# v0.11.0 fix-empty-model-content
# ---------------------------------------------------------------------------

import json
from pathlib import Path

from ctxfeed.cache_plan import CachePlan
from ctxfeed.ingest import CacheStore, IngestConfig, IngestEngine


@pytest.mark.parametrize("content", ["", "   ", "\n\t "])
def test_base_chat_client_empty_or_whitespace_content_raises_model_api_error(
    monkeypatch, content
):
    payload = {
        "choices": [
            {"message": {"content": content}, "finish_reason": "content_filter"}
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 0},
    }
    fake = _patch_httpx(
        monkeypatch,
        [_FakeResp(200, payload=payload, text=json.dumps(payload))],
    )
    client = _live_client()
    with pytest.raises(ModelAPIError) as ei:
        client.query("prompt", "where is auth?")
    err = ei.value
    assert err.status_code == 200
    assert "no message content" in str(err)
    assert len(fake.posts) == 1


@pytest.mark.parametrize("content", ["", "   "])
def test_call_glm_empty_or_whitespace_content_raises_model_api_error(
    tmp_path: Path, monkeypatch, content
):
    from ctxfeed import ingest as ingest_module

    payload = {
        "choices": [
            {"message": {"content": content}, "finish_reason": "content_filter"}
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 0},
    }
    fake = _FakeClient([_FakeResp(200, payload=payload, text=json.dumps(payload))])
    monkeypatch.setattr(ingest_module.httpx, "Client", lambda **kw: fake)
    monkeypatch.setattr(ingest_module.time, "sleep", lambda _s: None)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    cfg = IngestConfig(
        api_key="k-test",
        api_base="https://example.test/v1",
        cache_db=str(tmp_path / "cache.db"),
    )
    with IngestEngine(cfg) as engine:
        with pytest.raises(ModelAPIError) as ei:
            engine.ingest_repo(repo)
    assert ei.value.status_code == 200
    assert len(fake.posts) == 1


def test_cacheplan_empty_content_does_not_warm_cache(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    payload = {
        "choices": [
            {"message": {"content": ""}, "finish_reason": "content_filter"}
        ]
    }
    _patch_httpx(
        monkeypatch,
        [_FakeResp(200, payload=payload, text=json.dumps(payload))],
    )
    cfg = IngestConfig(cache_db=str(tmp_path / "cache.db"))
    client = BaseChatClient(
        ModelConfig(
            api_key="k-test",
            api_base="https://example.test/v1",
            model="glm-5.2",
        )
    )
    cp = CachePlan(repo, config=cfg, model=client)
    with pytest.raises(ModelAPIError):
        cp.query("where is auth?")
    cp.close()
    cache = CacheStore(cfg.cache_db)
    assert cache.cached_hashes() == set()
    runs = cache._connect().execute("SELECT count(*) FROM ingest_runs").fetchone()
    assert runs[0] == 0


def test_mcp_query_repo_surfaces_empty_content_error(tmp_path: Path, monkeypatch):
    from ctxfeed import mcp_server as ms_module

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    payload = {
        "choices": [
            {"message": {"content": ""}, "finish_reason": "content_filter"}
        ]
    }
    _patch_httpx(
        monkeypatch,
        [_FakeResp(200, payload=payload, text=json.dumps(payload))],
    )
    cfg = IngestConfig(cache_db=str(tmp_path / "cache.db"))

    def _patched_for_repo(root, model):
        return CachePlan(
            root,
            config=cfg,
            model=BaseChatClient(
                ModelConfig(
                    api_key="k-test",
                    api_base="https://example.test/v1",
                    model="glm-5.2",
                )
            ),
        )

    monkeypatch.setattr(ms_module, "_for_repo", _patched_for_repo)
    server = ms_module.build_server(str(repo))
    tools = {t.name: t.fn for t in server._tool_manager.list_tools()}
    out = tools["query_repo"](question="where is auth?", repo=str(repo), model="")
    assert out.startswith("[ctxfeed] error:")
    assert "no message content" in out
    cache = CacheStore(cfg.cache_db)
    assert cache.cached_hashes() == set()
