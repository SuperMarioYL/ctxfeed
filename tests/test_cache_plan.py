"""Tests for ctxfeed.cache_plan — the v0.2 cost-path fix + DeepSeek selection.

Covers:
- fix-cost-path-cache-pollution: cost_delta / files_vs_cap / cost_and_files
  are read-only — they do NOT persist cache keys or record ingest runs, so a
  `ctxfeed cost` query on a fresh clone cannot inflate the cache_hit metric on
  the next `ctxfeed init`.
- feat-deepseek-selectable-fallback: for_repo(model="deepseek") builds a
  DeepSeekClient and recomputes the budget window to 128k.
All tests run in dry-run mode (no API key).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ctxfeed.cache_plan import CachePlan
from ctxfeed.ingest import CacheStore, IngestConfig
from ctxfeed.models.deepseek import DEEPSEEK_CONTEXT_WINDOW, DeepSeekClient
from ctxfeed.models.glm import GLMClient


@pytest.fixture()
def tiny_repo(tmp_path: Path) -> Path:
    """A 4-file repo: stable_prefix (README, pyproject) + body (2 .py)."""
    (tmp_path / "README.md").write_text("# tiny\nA small test repo.\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "tiny"\nversion = "0.1"\n', encoding="utf-8"
    )
    (tmp_path / "auth.py").write_text(
        "def login(user):\n    return user == 'admin'\n", encoding="utf-8"
    )
    (tmp_path / "utils.py").write_text("def helper():\n    return 42\n", encoding="utf-8")
    return tmp_path


def _fresh_plan(root: Path, tmp_path: Path, **kw) -> CachePlan:
    cfg = IngestConfig(dry_run=True, cache_db=str(tmp_path / "cache.db"))
    return CachePlan.for_repo(root, config=cfg, **kw)


# ---------------------------------------------------------------------------
# fix-cost-path-cache-pollution
# ---------------------------------------------------------------------------

def test_cost_delta_does_not_persist_cache(tiny_repo: Path, tmp_path: Path):
    """cost_delta() must not write cache keys or record an ingest run."""
    with _fresh_plan(tiny_repo, tmp_path) as cp:
        cp.cost_delta()  # read-only
        cache = CacheStore(cp.config.cache_db)
        assert cache.cached_hashes() == set()  # no puts
        runs = cache._connect().execute("SELECT count(*) FROM ingest_runs").fetchone()
        assert runs[0] == 0  # no record_run


def test_files_vs_cap_does_not_persist_cache(tiny_repo: Path, tmp_path: Path):
    """files_vs_cap() must not write cache keys or record an ingest run."""
    with _fresh_plan(tiny_repo, tmp_path) as cp:
        cp.files_vs_cap()
        cache = CacheStore(cp.config.cache_db)
        assert cache.cached_hashes() == set()
        runs = cache._connect().execute("SELECT count(*) FROM ingest_runs").fetchone()
        assert runs[0] == 0


def test_cost_and_files_single_pass_no_persist(tiny_repo: Path, tmp_path: Path):
    """cost_and_files() returns both numbers from one non-persisting pass."""
    with _fresh_plan(tiny_repo, tmp_path) as cp:
        delta, fv = cp.cost_and_files()
    # both numbers populated
    assert delta.glm.total_cost >= 0
    assert fv["files_accepted"] >= 3
    assert fv["chatgpt_cap"] == 40
    # nothing persisted
    cache = CacheStore(cp.config.cache_db)
    assert cache.cached_hashes() == set()
    runs = cache._connect().execute("SELECT count(*) FROM ingest_runs").fetchone()
    assert runs[0] == 0


def test_ingest_still_persists(tiny_repo: Path, tmp_path: Path):
    """The genuine ingest path still persists cache + records a run (regression
    guard: the read-only fix must not have broken the persisting path)."""
    with _fresh_plan(tiny_repo, tmp_path) as cp:
        cp.ingest()
        cache = CacheStore(cp.config.cache_db)
        assert len(cache.cached_hashes()) >= 3  # puts happened
        runs = cache._connect().execute("SELECT count(*) FROM ingest_runs").fetchone()
        assert runs[0] == 1  # one ingest run recorded


def test_cost_after_ingest_does_not_inflate_cache_hit(tiny_repo: Path, tmp_path: Path):
    """Regression for the original bug: a `cost` query must not make a later
    `init` report falsely-inflated cache hits. The cost path is read-only, so
    the cache state is owned solely by real ingests."""
    with _fresh_plan(tiny_repo, tmp_path) as cp:
        cp.cost_delta()  # read-only — must not persist
        cp.files_vs_cap()  # read-only — must not persist
        # Now a real ingest — first ingest is a cold start (0% cache hit).
        result = cp.ingest()
        assert result.plan.cache_hit_rate == 0.0  # cold start, cost path didn't pre-fill


# ---------------------------------------------------------------------------
# feat-deepseek-selectable-fallback
# ---------------------------------------------------------------------------

def test_for_repo_default_is_glm(tiny_repo: Path, tmp_path: Path):
    cp = _fresh_plan(tiny_repo, tmp_path)
    assert isinstance(cp.model, GLMClient)
    assert cp.config.window == 1_000_000  # GLM-5.2 1M


def test_for_repo_deepseek_selectable(tiny_repo: Path, tmp_path: Path):
    """for_repo(model='deepseek') builds a DeepSeekClient + 128k window."""
    cp = CachePlan.for_repo(
        tiny_repo,
        config=IngestConfig(dry_run=True, cache_db=str(tmp_path / "ds.db")),
        model="deepseek",
    )
    assert isinstance(cp.model, DeepSeekClient)
    assert cp.config.window == DEEPSEEK_CONTEXT_WINDOW  # 128_000
    assert cp.config.window == 128_000


def test_for_repo_deepseek_dry_run_query(tiny_repo: Path, tmp_path: Path):
    """A DeepSeek-selected plan still answers in dry-run (no DEEPSEEK_API_KEY)."""
    cp = CachePlan.for_repo(
        tiny_repo,
        config=IngestConfig(dry_run=True, cache_db=str(tmp_path / "ds.db")),
        model="deepseek",
    )
    with cp:
        qr = cp.query("where is auth?")
    assert "[dry-run" in qr.answer
    assert qr.files_in_context >= 3


# ---------------------------------------------------------------------------
# feat-gitignore-aware-scan
# ---------------------------------------------------------------------------

def test_scan_repo_respects_gitignore(tmp_path: Path):
    """scan_repo honors .gitignore so generated/ignored files are excluded."""
    (tmp_path / "README.md").write_text("# r\n", encoding="utf-8")
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "generated.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "bundle.py").write_text("z = 3\n", encoding="utf-8")
    # .gitignore: drop generated.py and the whole dist/ dir.
    (tmp_path / ".gitignore").write_text("generated.py\ndist/\n", encoding="utf-8")

    from ctxfeed.ingest import scan_repo

    chunks = scan_repo(tmp_path, IngestConfig())
    paths = sorted(c.path for c in chunks)
    assert "keep.py" in paths
    assert "README.md" in paths
    assert "generated.py" not in paths  # gitignored
    assert not any(p.startswith("dist/") for p in paths)  # gitignored dir


def test_scan_repo_ctxfeedignore_overrides_gitignore(tmp_path: Path):
    """An explicit .ctxfeedignore is applied alongside .gitignore."""
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "local.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / ".ctxfeedignore").write_text("local.py\n", encoding="utf-8")

    from ctxfeed.ingest import scan_repo

    chunks = scan_repo(tmp_path, IngestConfig())
    paths = sorted(c.path for c in chunks)
    assert "keep.py" in paths
    assert "local.py" not in paths  # ctxfeedignored


# ---------------------------------------------------------------------------
# v0.11.0 fixes: fix-list-files-token-budget, fix-cacheplan-model-window,
# fix-cacheplan-dry-run
# ---------------------------------------------------------------------------

from ctxfeed import models as models_module
from ctxfeed.ingest import count_tokens
from ctxfeed.models import ModelConfig
from ctxfeed.models.deepseek import DeepSeekConfig

_ENV_KEYS = ("ZHIPU_API_KEY", "GLM_API_KEY", "DEEPSEEK_API_KEY", "CTXFEED_MODEL")


@pytest.fixture()
def clean_env(monkeypatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _text_with_tokens(target: int) -> str:
    """Build deterministic content whose count_tokens() equals ``target``."""
    unit = "x = 1\n"
    per = max(1, count_tokens(unit))
    text = unit * (target // per)
    extra = ""
    while count_tokens(text + extra) < target and len(extra) < target * 8:
        extra += "a"
    return text + extra


def _make_budget_repo(tmp_path: Path, n_files: int, target_tokens: int) -> Path:
    repo = tmp_path / "budget_repo"
    repo.mkdir()
    body = _text_with_tokens(target_tokens)
    assert count_tokens(body) == target_tokens
    for i in range(n_files):
        (repo / f"mod{i}.py").write_text(body, encoding="utf-8")
    return repo


def _mcp_tools(repo: Path) -> dict:
    from ctxfeed import mcp_server as ms_module

    server = ms_module.build_server(str(repo))
    return {t.name: t.fn for t in server._tool_manager.list_tools()}


def test_list_files_fits_budget_and_matches_query(tmp_path: Path, clean_env):
    """list_files serves only the budgeted plan query_repo actually sends."""
    repo = _make_budget_repo(tmp_path, 4, 43_200)
    cfg = IngestConfig(cache_db=str(tmp_path / "cache.db"))
    with CachePlan.for_repo(repo, model="deepseek", config=cfg) as cp:
        assert cp.config.window == DEEPSEEK_CONTEXT_WINDOW
        files = cp.list_files()
        assert len(files) == 2
        assert files.skipped == 2
        # list_files is read-only: the cache stays cold.
        cache = CacheStore(cp.config.cache_db)
        assert cache.cached_hashes() == set()
        runs = cache._connect().execute("SELECT count(*) FROM ingest_runs").fetchone()
        assert runs[0] == 0
        qr = cp.query("where is auth?")
    assert qr.files_in_context == len(files)


def test_mcp_list_files_reports_budgeted_files_and_skipped(tmp_path: Path, clean_env):
    repo = _make_budget_repo(tmp_path, 4, 43_200)
    tools = _mcp_tools(repo)
    out = tools["list_files"](repo=str(repo), model="deepseek")
    assert "2 ingestible files" in out
    assert "2 skipped" in out
    # read-only: no cache keys or ingest runs persisted by list_files
    cache = CacheStore(str(repo / ".ctxfeed" / "cache.db"))
    assert cache.cached_hashes() == set()
    runs = cache._connect().execute("SELECT count(*) FROM ingest_runs").fetchone()
    assert runs[0] == 0
    answer = tools["query_repo"](question="q", repo=str(repo), model="deepseek")
    assert "2 files in context" in answer


def test_list_files_respects_explicit_custom_window(tmp_path: Path, clean_env):
    repo = _make_budget_repo(tmp_path, 8, 109)
    cfg = IngestConfig(
        window=400, headroom=50, cache_db=str(tmp_path / "cache.db")
    )
    with CachePlan(repo, config=cfg) as cp:
        assert cp.config.window == 400  # explicit non-default window preserved
        files = cp.list_files()
        assert len(files) == 2
        assert files.skipped == 6
        assert sum(f["tokens"] for f in files) == 218
        plan = cp.plan().plan
    assert [f["path"] for f in files] == [c.path for c in plan.ordered_chunks()]
    assert plan.total_tokens == 218
    assert plan.files == 2
    with CachePlan(repo, config=cfg) as cp:
        qr = cp.query("q")
    assert qr.files_in_context == 2


def test_list_files_under_budget_lists_all_files(tmp_path: Path, clean_env):
    repo = _make_budget_repo(tmp_path, 4, 43_200)
    cfg = IngestConfig(cache_db=str(tmp_path / "cache.db"))
    with CachePlan.for_repo(repo, model="glm", config=cfg) as cp:
        files = cp.list_files()
        assert len(files) == 4
        assert files.skipped == 0
        qr = cp.query("q")
    assert qr.files_in_context == 4


def test_cli_add_reports_budgeted_files_and_skipped(tmp_path: Path, clean_env):
    repo = _make_budget_repo(tmp_path, 4, 43_200)
    from typer.testing import CliRunner

    from ctxfeed.cli import get_app

    result = CliRunner().invoke(
        get_app(),
        ["add", str(repo), "--repo", str(repo), "--model", "deepseek"],
    )
    assert result.exit_code == 0, result.stdout
    assert "2 skipped" in result.stdout
    assert "mod0.py" in result.stdout
    assert "mod2.py" not in result.stdout  # over-budget file not listed
    cache = CacheStore(str(repo / ".ctxfeed" / "cache.db"))
    assert cache.cached_hashes() == set()
    runs = cache._connect().execute("SELECT count(*) FROM ingest_runs").fetchone()
    assert runs[0] == 0


def test_cacheplan_reconciles_window_with_supplied_deepseek_client(tmp_path: Path):
    repo = _make_budget_repo(tmp_path, 8, 63_700)  # ~509.6k tokens total
    shared = IngestConfig(cache_db=str(tmp_path / "cache.db"))
    client = DeepSeekClient(DeepSeekConfig(api_key="k"))
    with CachePlan(repo, config=shared, model=client) as cp:
        assert cp.config.window == 128_000
        assert cp.config.api_key == "k"
        res = cp.plan()
        assert res.plan.budget.window == 128_000
        assert res.plan.files == 1
        assert len(res.plan.skipped) == 7
        assert count_tokens(res.prompt) <= 128_000 - 8_000
    # caller-shared config untouched
    assert shared.window == 1_000_000
    assert shared.api_key == ""


class _RecordingHttpx:
    def __init__(self):
        self.posts: list = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None):
        self.posts.append((url, json, headers))
        raise AssertionError("dry-run must not make a live provider call")


def test_cacheplan_dry_run_propagates_to_all_entry_points(tmp_path: Path, monkeypatch):
    repo = _make_budget_repo(tmp_path, 2, 20)
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    # A key in the environment must not turn dry_run=True into a live call.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key")
    recorder = _RecordingHttpx()
    monkeypatch.setattr(models_module.httpx, "Client", lambda **kw: recorder)

    with CachePlan.for_repo(
        repo, model="deepseek", config=IngestConfig(dry_run=True)
    ) as cp:
        assert cp.model.config.effective_dry_run() is True
        assert cp.ingest().dry_run is True
        assert "[dry-run" in cp.query("q").answer

    with CachePlan.for_repo(
        repo, config=IngestConfig(dry_run=True, api_key="k")
    ) as cp:
        assert cp.model.config.effective_dry_run() is True
        assert cp.ingest().dry_run is True
        assert "[dry-run" in cp.query("q").answer

    with CachePlan(
        repo, config=IngestConfig(dry_run=True, api_key="k")
    ) as cp:
        assert cp.model.config.effective_dry_run() is True
        assert cp.ingest().dry_run is True
        assert "[dry-run" in cp.query("q").answer

    supplied = DeepSeekClient(DeepSeekConfig(api_key="env-key"))
    with CachePlan(
        repo, config=IngestConfig(dry_run=True), model=supplied
    ) as cp:
        assert cp.model.config.effective_dry_run() is True
        assert "[dry-run" in cp.query("q").answer

    assert recorder.posts == []

    # Control: dry_run=False with a key still selects the live path.
    control = CachePlan(
        repo,
        config=IngestConfig(api_key="k", cache_db=str(tmp_path / "live.db")),
    )
    assert control.model.config.effective_dry_run() is False
    control.close()
