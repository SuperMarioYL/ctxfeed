# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.0] - 2026-12-22

### Fixed

- **fix-list-files-token-budget**: `CachePlan.list_files` and CLI `ctxfeed add` now preview the budgeted `ShardPlan` that `query_repo` serves: the listing is derived from a non-persisting budgeted plan, returns only `plan.ordered_chunks()`, and reports the skipped file count (labelled repo-wide when `ctxfeed add` filters to a subpath). The cache stays cold (no cache keys or ingest runs persisted).
- **fix-cacheplan-model-window**: `CachePlan` reconciles its `TokenBudget` window and API key with a supplied model client (`GLM` 1,000,000; `DeepSeek` 128,000) while preserving an explicit non-default caller window and leaving a caller-shared `IngestConfig` unmutated.
- **fix-corrupt-cache-page-crash**: a corrupt SQLite data page (intact header/schema) now routes through the existing quarantine/rebuild/degraded fallback instead of crashing `cost` and planning commands with `sqlite3.DatabaseError`.
- **fix-header-valid-corrupt-cache-quarantine**: a header-valid but truncated/malformed cache file is quarantined to `cache.db.corrupt-<epoch>` and rebuilt, so the on-disk cache heals instead of degrading to memory on every run; a transient lock still degrades without moving the file.
- **fix-tokenizer-special-token-crash**: `count_tokens` encodes literal tiktoken special-token text as ordinary content (`disallowed_special=()`), so scanning files containing `<|endoftext|>` and similar tokens no longer crashes `init`, `cost` or planning.
- **fix-gitignore-bom**: `.gitignore` and `.ctxfeedignore` are read BOM-stripped (`utf-8-sig`), so a leading UTF-8 BOM no longer disables the first ignore pattern.
- **fix-empty-model-content**: empty or whitespace-only model message content is treated as missing and raises `ModelAPIError` instead of being accepted as a successful answer; no cache keys or ingest runs are written and MCP `query_repo` returns the structured error.
- **fix-cacheplan-dry-run**: `IngestConfig.dry_run` is propagated into `CachePlan` adapter configs so `dry_run=True` never makes a live provider call.

### Changed

- Bumped version to 0.11.0 (`__version__`, `VERSION`, `pyproject.toml`, both README chips, `web/site.json` provenance + footer tag, `docs/demo-results.json`).

## [0.10.0] - 2026-11-19

### Fixed

- **m1_cache_store_degrade**: an unusable `.ctxfeed/cache.db` now degrades to a rebuilt cold cache instead of crashing every plan command. `CacheStore._connect` (`src/ctxfeed/ingest.py`) ran `sqlite3.connect` + `CREATE TABLE` with no failure handling, and every plan path funnels through it (`build_shard_plan` → `cache.delta`; `CachePlan._build_plan`; the CLI and MCP tools), so a truncated/garbage cache file — or a path that is a directory / not writable — surfaced as a raw traceback: `ctxfeed cost` exited 1 with `sqlite3.DatabaseError: file is not a database`, even on the documented no-key dry-run path. The store now quarantines a corrupt cache file to `<db>.corrupt-<epoch>` and rebuilds it; if the path itself cannot be opened it falls back to an in-memory store for that run (`CacheStore.degraded`), writing one stderr line. The cache is disposable hash bookkeeping, so the outcome is a cold start (`cache_hit_rate=0`), never data loss. Only `sqlite3.DatabaseError`/`OSError` are caught.
- **m2_engine_cache_anchor**: a reused `IngestEngine` / `ShardPlanBuilder` now re-anchors its cache per repo-rooted call and never mutates a caller-shared `IngestConfig`. `_ensure_cache_anchored` wrote the first resolved absolute path back into `self.config.cache_db`, so after ingesting repo A the engine stayed pinned there: repo B's identical files reported `cache_hit_rate=1.0` without ever being ingested, repo B never got its own `.ctxfeed/cache.db`, and the caller's config object was modified — the v0.3 CWD-collision bug and the v0.8 shared-config invariant, both violated on the lower-level engine path. Both owners now keep the unresolved `cache_db` spec, resolve it from that spec on every call, reopen the store when the path changes, and rebind `self.config` with `dataclasses.replace()` instead of assigning into it. Absolute specs still pass through unchanged.
- **m3_prompt_envelope_budget**: the per-file prompt wrapper is now charged to the token budget, so a plan reported as fitting actually fits the model window. Packing (`build_shard_plan`, `build_ingest_order`) charged only `chunk.tokens`, while `format_ingest_prompt` wraps every file as `\n<file path="...">\n...\n</file>` — measured 522 extra tokens over 37 files here (14.1/file) against a fixed 8,000-token headroom, which roughly 570 files exhaust. A 1,000-file plan at ~99% content fit therefore emitted ~14k uncharged tokens and overflowed GLM-5.2's window on a live call. Both packing loops now reserve a cheap envelope estimate computed from the wrapper/path only (never re-tokenizing content; measured conservative), and `ShardPlan.envelope_tokens` reports the reservation. `total_tokens` / `fit_ratio` keep their documented content-token meaning, so the cost dashboard is unchanged.
- **m5_version_lockstep**: the README version chips are now guard-tested — the last version surface without one. Version drift is this repo's most-repeated defect (v0.4.0 Python surfaces, v0.7.0 site meta, v0.9.0 site footer + demo provenance); `tests/test_version.py` guarded every surface except `README.md` and `README.en.md`, whose `vX.Y.Z` chips were hand-edited each release. A guard now asserts both chips equal `v` + `__version__`.

### Changed

- **m4_single_plan_entry**: `CachePlan._build_plan_readonly` is gone. Since v0.6 moved cache persistence out of `_build_plan` into `_persist_plan`, the two methods were byte-identical, but the twin's docstring still claimed the ingest path persisted and that read-only callers MUST use it — a false statement on the hottest planning path. One entry point now serves both roles; the unused `CachePlan._builder` attribute (which shared the config object) is also removed. No behavior change: `cost_delta` / `files_vs_cap` / `cost_and_files` still leave the cache cold.
- Bumped version to 0.10.0 (`__version__`, `VERSION`, `pyproject.toml`, both README chips, `web/site.json` provenance + footer tag, `docs/demo-results.json`).

## [0.9.0] - 2026-10-17

### Fixed

- **fix-site-footer-version-drift**: the last two unguarded site version surfaces are refreshed and the whole site surface is now guard-tested. The v0.8.0 release (milestone fix-site-provenance-version-drift) refreshed `web/site.json` `meta.source_version` / `meta.content_version` but shipped with `footer.tag` still reading `0.7.0 · Python 3.12+ · MIT` (`web/site.json`) — user-visible: the published Pages bundle at ctxfeed.lei6393.com embeds that literal stale string, so the public site footer advertised the previous version on the v0.8.0 release. `docs/demo-results.json` (the demo provenance referenced by `meta.demo_source`) also still read `"version": "0.7.0"`. This is the same drift class as v0.4.0 (Python surfaces) and v0.7.0 (site meta): the enabler was a guard gap — `tests/test_version.py` asserted the Python surfaces + `meta.source_version` only, leaving `footer.tag`, `meta.content_version`, and the demo provenance free to drift. With this release `footer.tag` reads `0.9.0 · Python 3.12+ · MIT`, `meta.content_version` / `meta.source_version` / `docs/demo-results.json` `version` read `0.9.0` / `v0.9.0` / `0.9.0`, and `tests/test_version.py` gained two guards: `footer.tag` starts with the shipped version and `meta.content_version == __version__`, plus `docs/demo-results.json` `version == __version__` — so the next release cannot ship a stale site surface anywhere.

### Changed

- Bumped version to 0.9.0 (`__version__`, `VERSION`, `pyproject.toml`, `web/site.json` provenance + footer tag, `docs/demo-results.json`, README version chips).

## [0.8.0] - 2026-09-13

### Fixed

- **fix-mcp-2x-fastmcp-import**: the MCP server import is now dual-compatible with both mcp 1.x and mcp 2.x. `build_server` (`src/ctxfeed/mcp_server.py`) imported `from mcp.server.fastmcp import FastMCP` — mcp 1.x only — while `pyproject.toml` declared the dependency unbounded (`mcp>=1.2`). The mcp SDK shipped 2.x, which renamed FastMCP to MCPServer and removed `mcp.server.fastmcp`, so the stdio MCP server crashed on import for every fresh install that resolved mcp 2.x (`pip install ctxfeed` / `uvx ctxfeed mcp`), and CI was red on main for both Python 3.12 and 3.13 (`ModuleNotFoundError` in the three `tests/test_v070.py` MCP tests). The import now tries mcp 1.x's FastMCP and falls back to mcp 2.x's `MCPServer` (verified against the real mcp 2.2.0: the `instructions=` kwarg, `@server.tool()`, `run(transport="stdio")`, and `_tool_manager.list_tools()` are all identical for ctxfeed's usage), and the dependency is bounded to `mcp>=1.2,<3` so a future mcp 3.x cannot break it silently again. A regression test forces the fallback branch (simulated mcp 2.x layout) and asserts all three tools still register.
- **fix-for-repo-mutates-shared-config**: `CachePlan.for_repo` (`src/ctxfeed/cache_plan.py`) no longer mutates a caller-shared `IngestConfig`. The deepseek branch wrote `cfg.window = DEEPSEEK_CONTEXT_WINDOW` and both branches wrote `cfg.api_key` in place on the caller's object, so a shared config used for a deepseek plan then a glm plan carried DeepSeek's 128k window into every later GLM plan (the glm branch never reset it) — silently shrinking the GLM-5.2 budget to 12.8% and moving large repos' files into `skipped`. This contradicted the codebase's own documented invariant ("replace() keeps a caller-shared config object untouched", established for `cache_db` in v0.3). The effective config is now built with `dataclasses.replace()`, mirroring the cache-db anchoring pattern; api-key mirroring behavior is unchanged.
- **fix-site-provenance-version-drift**: the site provenance is guarded against release drift. The `v0.7.0` tag shipped with `web/site.json` `meta.source_version` still reading `v0.6.0` (the refresh landed only in post-release docs commits), and `tests/test_version.py` only asserted the Python surfaces (`__version__` / `VERSION` / pyproject), leaving the site surface free to drift release after release — this repo's recurring bug class (v0.4.0: Python surfaces; v0.7.0: site surface). With this release `meta.source_version` reads `v0.8.0`, and `test_version.py` now asserts `site.json meta.source_version == "v" + __version__` so the next release cannot ship a stale site surface.

### Changed

- Bumped version to 0.8.0 (`__version__`, `VERSION`, `pyproject.toml`, `web/site.json` provenance, README version chips).

## [0.7.0] - 2026-08-31

### Fixed

- **fix-mcp-query-repo-unhandled-model-error**: the MCP `query_repo` tool (`mcp_server.py`) called `cp.query(question)` with no `try/except` around `ModelAPIError`, so a terminal model failure — a bad/expired GLM key surfacing as a terminal 401, or a 429/503/504 exhausting the retry budget — propagated uncaught through the FastMCP tool boundary. The structured `ModelAPIError` (status_code + model name + body excerpt) that the v0.2/v0.3 model-layer fixes (`fix-api-transient-errors`, `fix-ingest-engine-no-retry`) deliberately built was discarded at the tool boundary; the agent got a generic framework error instead of a readable "GLM-5.2 API error 401: invalid api key" string. This contradicted the v0.2 changelog ("the MCP query_repo tool returns a structured error instead of a raw httpx traceback") and the tool's own docstring. `query_repo` now catches `ModelAPIError` and returns `[ctxfeed] error: <model-layer message>` (which carries the model + status + body excerpt), so a terminal failure surfaces as a structured tool result instead of a raw exception. No change to the retry/backoff logic (that already lives correctly in the model layer) — only the tool-boundary error shape.
- **fix-init-redundant-double-scan**: the CLI `init` command (`cli.py`) called `cp.ingest()` (which scans+tokenizes+hashes+centrality-ranks the whole repo via `_build_plan` → `scan_repo` + `build_shard_plan`) and then `cp.files_vs_cap()` (which via `_build_plan_readonly` re-scanned+re-tokenized+re-hashed+re-ranked the WHOLE repo a second time) solely to read a file count `result.files` already held. On a 1000-file repo this doubled the scan+hash work on every `ctxfeed init`. The v0.2 fix (`fix-cost-path-cache-pollution`) already established the single-pass `cost_and_files()` pattern for the `cost` path; `init` was missed. `init` now derives the files-vs-cap dict inline from `result.files` + the `CHATGPT_FILE_CAP` constant — identical dict, one scan instead of two, and no re-scan race (the two scans could previously diverge if files changed between them).

## [0.6.0] - 2026-08-23

### Fixed

- **fix-cache-polluted-on-failed-model-call**: `CachePlan._build_plan` (`cache_plan.py`) ran the cache writes (`self.cache.put` + `self.cache.record_run`) BEFORE the model call that `ingest()` (`self.model.ingest`) and `query()` (`self.model.query`) make, so a live call that failed AFTER persist — a bad/expired key surfacing as a terminal 401 `ModelAPIError`, or a 429/503/504 exhausting the retry budget — still warmed the cache and logged an `ingest_run`. The very next `ingest`/`query` then computed delta against the warmed cache and reported `cache_hit_rate=100%` (the CLI `init` cache-hit row and the MCP `list_files` 'cached' flag) with no real ingest having succeeded. The persist logic is now factored into a `_persist_plan(plan)` helper called only AFTER `self.model.ingest`/`self.model.query` returns successfully, mirroring `IngestEngine.ingest_repo`'s persist-after-call ordering (`ingest.py`); `plan()` (no model call) keeps persisting inline. Same persist semantics (same keys, same `record_run` shape) — only the ordering moved. A failed model call now leaves the cache and the `ingest_runs` ledger untouched, so the next call's `cache_hit_rate` stays honest.

## [0.5.0] - 2026-08-19

### Fixed

- **fix-stale-version-strings-v040**: the v0.4.0 release shipped but its version surfaces still read `0.3.0` — `__version__` (`src/ctxfeed/__init__.py`), `VERSION`, and `pyproject.toml` `version` were never bumped on the `v0.4.0` release commit (`fd659a3`), so `ctxfeed --version`, `pip show ctxfeed`, and the MCP server all misreported as `0.3.0`. Bumped all three surfaces to `0.5.0`; backfilled the missing `[0.4.0]` CHANGELOG section; and added `tests/test_version.py` asserting `__version__ == VERSION == pyproject version` to prevent a future repeat.

## [0.4.0] - 2026-08-16

### Fixed

- **fix-count-tokens-empty-string**: `count_tokens("")` returned `max(1, 0) == 1` on the tiktoken-absent char-fallback path (`max(1, len(text) // 4)`), contradicting `tests/test_ingest.py::test_count_tokens_positive` (which asserts 0). The primary tiktoken path was already correct, so the bug was masked wherever tiktoken is importable and only fired on the char-fallback path hit in air-gapped / no-net environments — precisely ctxfeed's CN air-gap target segment. Now guards `if not text: return 0` before the floor.
- **fix-cache-hits-chunk-vs-hash**: `cache_hits` / `cache_misses` in `CachePlan._build_plan` (`cache_plan.py`) and `ShardPlanBuilder.build` (`shard.py`) were computed hash-level (`plan.files - len(plan.delta)`), but `plan.files` counts CHUNKS while `plan.delta` is a set of HASHES — duplicate-content files (empty `__init__.py`, vendored copies, identical lockfiles) inflated `cache_hit`. Now computed chunk-level (`sum(1 for c in plan.ordered_chunks() if c.hash not in plan.delta)`), matching the existing correct `ShardPlan.cache_hit_rate`.
- **fix-glm-response-choices-unguarded**: `IngestEngine._call_glm` (`ingest.py`) and `BaseChatClient._call` (`models/__init__.py`) indexed `data["choices"][0]["message"]["content"]` with no shape guard on a 200, so a content-filtered or malformed response (`{"choices": []}`, `{"choices": [{"message": {"content": null}}]}`, or a missing-`choices` body) escaped as IndexError / KeyError / silent None instead of the structured `ModelAPIError`. Now validates the shape via a shared `_extract_message_content` helper and raises `ModelAPIError` on a malformed 200, mirroring the terminal-error branch.

## [0.3.0] - 2026-08-11

### Fixed

- **fix-ctxfeed-model-env-shadowed**: `CTXFEED_MODEL` now actually selects the backing model when `--model` is omitted. Every CLI command (`init` / `add` / `cost` / `mcp`) declared `model: str = typer.Option("glm", ...)`, so typer always passed the truthy string `"glm"` when `--model` was omitted, and `_resolve_model`'s `model or env` short-circuited to `"glm"` — the env var was never read end-to-end (CLI → `run_stdio` → `build_server` → `_resolve_model`). The four typer defaults are now `None` (falsy), so `_resolve_model` falls through to `CTXFEED_MODEL` (then `"glm"`). This unblocks the documented DeepSeek-via-env selection on the primary MCP surface.
- **fix-cache-db-cwd-relative**: the SQLite `cache_db` default (`.ctxfeed/cache.db`) is now anchored to the repo root, not the process CWD. Previously `CacheStore` opened it relative to the CWD, so two repos ingested from the same CWD shared one cache — content-equal files (identical README, lockfiles, vendored code) falsely registered as cache hits, inflating the user-facing `cache_hit` metric. `CachePlan`, `IngestEngine`, and `ShardPlanBuilder` now resolve a relative `cache_db` to an absolute path under the repo root; absolute paths pass through unchanged.
- **fix-ingest-engine-no-retry**: `IngestEngine._call_glm` (the m1 repo-QA path) now retries transient failures (429/503/504) with exponential backoff and raises a structured `ModelAPIError` (status_code + body excerpt + model name) on terminal failure, mirroring `BaseChatClient._call` (the m2/m3 path). Previously it did a single `httpx.Client.post` + `resp.raise_for_status()`, surfacing a raw `httpx.HTTPStatusError` on a 401 and skipping retry on 429/5xx — contradicting the v0.2 changelog's "structured error ... clear 401 message for a bad key". The lower-level API now matches the higher-level one.

### Changed

- Bumped version to 0.3.0 (`__version__`, `VERSION`, `pyproject.toml`).
- `tests/test_v030.py` covering all three fixes: env-driven model selection (incl. an end-to-end `ctxfeed init` CLI run), per-repo cache anchoring (two CWDs don't collide), and the IngestEngine retry + `ModelAPIError` contract (401 terminal, 429/5xx retried, budget exhausted).

## [0.2.0] - 2026-08-03

### Fixed

- **fix-cost-path-cache-pollution**: `ctxfeed cost` (CLI) and the MCP `cost_delta` tool no longer mutate the cache store. Previously `CachePlan._build_plan` always persisted cache keys + recorded an ingest_run, so a read-only cost query on a fresh clone falsely inflated the `cache_hit` metric on the next `ctxfeed init` and scanned the repo twice. Both numbers now come from a single non-persisting plan pass (`cost_and_files`).
- **fix-api-transient-errors**: `BaseChatClient._call` now retries transient GLM/DeepSeek API failures (429/503/504) with exponential backoff and raises a structured `ModelAPIError` (status_code + body excerpt + model name) on terminal failures, so the MCP `query_repo` tool returns a structured error instead of a raw httpx traceback (notably a clear 401 message for a bad key).

### Added

- **feat-deepseek-selectable-fallback**: DeepSeek V4 is now a reachable cost-fallback model. `ctxfeed init/cost/mcp --model deepseek` (or the `CTXFEED_MODEL` env var) selects the DeepSeek V4 client and recomputes the `TokenBudget` against its 128k window. GLM-5.2 remains the default primitive; this is explicit selection, not a unified-API veneer. Strengthens kill-criterion #3's DeepSeek hedge.
- **feat-gitignore-aware-scan**: `scan_repo` now honors the repo's `.gitignore` (and an optional `.ctxfeedignore` override) via `pathspec`, so generated/ignored files not in the hardcoded ignore tuple are excluded — wasting less of the context budget. The hardcoded ignore list stays as a baseline floor.
- New dependency `pathspec>=0.3` for gitwildmatch pattern parsing.
- `tests/test_cache_plan.py` and `tests/test_models.py` covering the cost-path no-persist invariant, the DeepSeek model selection + 128k budget, and the API retry + structured-error behavior.

### Changed

- Bumped version to 0.2.0 (`__version__`, `VERSION`, `pyproject.toml`).

## [0.1.0] - 2026-07-18

### Added

- **m1_ingest_benchmark**: Ingest 1000 files from a public medium-size repo into GLM-5.2's 1M-token window, run a repo-QA benchmark against a 200k-RAG baseline, and measure retrieval quality (kill-check).
- **m2_shard_mcp**: Cache-aware `ShardPlan` (stable_prefix + repo_body + delta) and stdio MCP server exposing `query_repo` and `list_files` tools so Claude Code / Cursor / Codex query the whole repo in one round-trip.
- **m3_ship_cli**: `uvx ctxfeed init/add/cost` CLI with rich output and a cost-delta dashboard comparing per-query token cost against Opus at equal repo size.
