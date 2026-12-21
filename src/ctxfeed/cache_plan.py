"""ctxfeed cache_plan — the orchestration layer over ShardPlan + models.

This module is the single integration point the higher layers (the m2
MCP server, the m3 CLI) call. It ties together:

- :class:`~ctxfeed.shard.ShardPlanBuilder` — the cache-aware ingest
  ordering primitive (stable_prefix + repo_body + delta).
- :class:`~ctxfeed.models.glm.GLMClient` (primary) / DeepSeek V4
  (cost-fallback) — the per-model API adapter.
- :class:`~ctxfeed.ingest.CacheStore` — prefix-cache reuse bookkeeping.
- :func:`~ctxfeed.cost.delta.compute_cost_delta` — the per-query token
  cost vs Opus dashboard data.

Putting this here means the MCP server and the CLI share *one* code path
for "scan a repo → plan → serve / query / report cost" — no drift
between the two consumer surfaces, and the per-model primitive stays
clean (swap GLM ↔ DeepSeek without touching ingest ordering).

Design notes:
- **Per-model**: per mvp_plan §6, the primitive is GLM-5.2 1M
  specifically. :class:`CachePlan` defaults to GLM; pass a
  :class:`~ctxfeed.models.deepseek.DeepSeekClient` to exercise the
  cost-fallback (the budget window shrinks to DeepSeek's 128k).
- **Dry-run**: with no API key, every model call returns a deterministic
  mock, so :meth:`query` and :meth:`ingest` work end-to-end in CI.
- **Cache-aware**: re-ingest after :meth:`plan` shrinks the delta
  (only changed files are "misses") — the prefix-cache reuse signal.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, is_dataclass, replace
from pathlib import Path
from typing import Any, Optional

from .cost import CostDelta, compute_cost_delta
from .cost.delta import CHATGPT_FILE_CAP
from .ingest import (
    CacheStore,
    FileChunk,
    IngestConfig,
    IngestResult,
    QueryResult,
    TokenBudget,
    _resolve_cache_db,
    format_ingest_prompt,
    scan_repo,
)
from .models import ModelClient, ModelResponse
from .models.glm import GLMClient, GLMConfig, GLM_CONTEXT_WINDOW
from .models.deepseek import DeepSeekClient, DeepSeekConfig
from .shard import ShardPlan, build_shard_plan

__all__ = [
    "CachePlan",
    "FileListing",
    "PlanResult",
]


class FileListing(list):
    """List of ingestible file dicts plus the budget-skipped count.

    Behaves like the plain ``list[dict]`` :meth:`CachePlan.list_files` used to
    return, while carrying ``skipped`` so the CLI and MCP surfaces can report
    the files the budgeted ShardPlan leaves out.
    """

    def __init__(self, items: list[dict], skipped: int):
        super().__init__(items)
        self.skipped = skipped


@dataclass
class PlanResult:
    """A flattened view of a :class:`~ctxfeed.shard.ShardPlan` + its prompt.

    The CLI prints :meth:`summary`; the MCP server returns
    :meth:`to_dict` over the wire. Kept separate from :class:`ShardPlan`
    so the wire payload is stable even if the ShardPlan struct grows.
    """

    plan: ShardPlan
    prompt: str
    model: str
    dry_run: bool

    @property
    def files(self) -> int:
        return self.plan.files

    @property
    def tokens(self) -> int:
        return self.plan.total_tokens

    def summary(self) -> str:
        return (
            f"{self.plan.summary()}  model={self.model}  "
            f"dry_run={'yes' if self.dry_run else 'no'}"
        )

    def to_dict(self) -> dict:
        d = self.plan.to_dict()
        d["model"] = self.model
        d["dry_run"] = self.dry_run
        d["prompt_chars"] = len(self.prompt)
        return d


def _with_dry_run(model: ModelClient) -> ModelClient:
    """Return a client whose adapter config honors ``dry_run=True``.

    v0.11 fix (fix-cacheplan-dry-run): CachePlan built adapter configs from
    ``api_key`` only, dropping ``IngestConfig.dry_run``, so a dry-run plan with
    a key present made live provider calls. Known adapters are rebuilt from a
    replaced config (caller's client object untouched); other clients have
    their dataclass config replaced in place.
    """
    cfg = getattr(model, "config", None)
    if not is_dataclass(cfg) or getattr(cfg, "dry_run", False):
        return model
    forced = replace(cfg, dry_run=True)
    if isinstance(model, (GLMClient, DeepSeekClient)):
        return type(model)(forced)
    model.config = forced
    return model


class CachePlan:
    """Cache-aware plan manager: scan → plan → serve / query / report cost.

    One instance per repo-root. The m2 MCP server constructs one per
    ``query_repo`` / ``list_files`` call; the m3 CLI constructs one per
    ``init`` / ``add`` / ``cost`` invocation. The shared :class:`CacheStore`
    (SQLite) persists across calls so the delta shrinks on re-ingest.

    Usage (dry-run — no API key needed, works in CI)::

        plan = CachePlan.for_repo("/path/to/repo")
        result = plan.ingest()
        print(result.summary())

        answer = plan.query("Where is the auth middleware?")
        print(answer.answer)

        delta = plan.cost_delta()
        # delta.savings_ratio_glm → the per-query savings vs Opus

    Usage (live, GLM API key from env)::

        plan = CachePlan.for_repo(
            "/path/to/1000-file-repo",
            glm=GLMConfig(api_key=os.environ["ZHIPU_API_KEY"]),
        )
    """

    def __init__(
        self,
        root: Path | str,
        *,
        config: IngestConfig | None = None,
        model: ModelClient | None = None,
    ):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Repo root not found: {self.root}")
        self.config = config or IngestConfig()
        # v0.3 fix (fix-cache-db-cwd-relative): anchor a relative cache_db to
        # the repo root so two repos run from the same process CWD don't share
        # one cache file — which would let content-equal files (README,
        # lockfiles, vendored code) falsely register as cache hits and inflate
        # the user-facing cache_hit metric. replace() keeps a caller-shared
        # config object untouched (the anchored path lives on self.config only).
        self.config = replace(
            self.config,
            cache_db=_resolve_cache_db(self.config.cache_db, self.root),
        )
        # The model client defaults to GLM-5.2 dry-run. The IngestConfig's
        # api_key/window flow into the ShardPlan budget; the model client's
        # api_key governs the actual API call. When the caller passes a
        # model with a key, we mirror it into the config so window/budget
        # stay consistent.
        if model is None:
            glm_cfg = GLMConfig(
                api_key=self.config.api_key,
                dry_run=self.config.dry_run,
            )
            model = GLMClient(glm_cfg)
        elif self.config.dry_run:
            # v0.11 fix (fix-cacheplan-dry-run): honor IngestConfig.dry_run even
            # when the caller supplied a live-looking client.
            model = _with_dry_run(model)
        self.model = model
        # v0.11 fix (fix-cacheplan-model-window): reconcile the TokenBudget
        # window with the model adapter's context window (GLM 1M, DeepSeek
        # 128k) and mirror the model's api_key, using replace() so a
        # caller-shared IngestConfig is never mutated. An explicit non-default
        # caller window (e.g. IngestConfig(window=400)) is preserved.
        model_window = getattr(model, "context_window", None)
        window = self.config.window
        if model_window is not None and window == GLM_CONTEXT_WINDOW:
            window = model_window
        self.config = replace(
            self.config,
            window=window,
            api_key=model.config.api_key or self.config.api_key,
        )
        self.cache = CacheStore(self.config.cache_db)

    @classmethod
    def for_repo(
        cls,
        root: Path | str,
        *,
        glm: Optional[GLMConfig] = None,
        config: IngestConfig | None = None,
        model: str = "glm",
        deepseek: Optional[DeepSeekConfig] = None,
    ) -> "CachePlan":
        """Build a :class:`CachePlan` rooted at ``root`` with a model client.

        v0.2 (feat-deepseek-selectable-fallback): ``model`` selects the backing
        model — ``"glm"`` (default, GLM-5.2 1M window) or ``"deepseek"`` (DeepSeek
        V4 128k window, the cost-fallback). The TokenBudget window is recomputed
        against the selected model's context window so the ShardPlan fits. GLM-5.2
        stays the default primitive; this is selection, not a unified-API veneer.

        For live GLM calls pass ``glm=GLMConfig(api_key=...)``; for live DeepSeek
        pass ``deepseek=DeepSeekConfig(api_key=...)`` (or rely on the DEEPSEEK_API_KEY
        env var). Omit both for the deterministic dry-run (CI / tests / first install).
        """
        cfg = config or IngestConfig()
        if model == "deepseek":
            ds_cfg = deepseek or DeepSeekConfig(
                api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
                dry_run=cfg.dry_run,
            )
            client: ModelClient = DeepSeekClient(ds_cfg)
        else:
            glm_cfg = glm or GLMConfig(
                api_key=cfg.api_key,
                dry_run=cfg.dry_run,
            )
            client = GLMClient(glm_cfg)
        # The model adapter's context_window and api_key are reconciled with the
        # config inside __init__ (v0.11 fix-cacheplan-model-window /
        # fix-cacheplan-dry-run); for_repo only selects the adapter.
        return cls(root, config=cfg, model=client)

    # -- core operations ------------------------------------------------

    def _build_plan(self) -> tuple[ShardPlan, str]:
        """Scan + plan + render prompt. Returns (plan, prompt). Never persists.

        v0.6 fix (fix-cache-polluted-on-failed-model-call): this method does
        not persist cache keys or record an ingest run. Persisting is gated on
        a successful model call — :meth:`ingest` / :meth:`query` call
        :meth:`_persist_plan` only AFTER ``self.model.ingest`` /
        ``self.model.query`` returns, mirroring
        :meth:`ctxfeed.ingest.IngestEngine.ingest_repo`'s persist-after-call
        ordering (ingest.py). A live call that fails AFTER this method (a bad
        key surfacing as a terminal 401, or a 429/503/504 exhausting the retry
        budget) must not warm the cache or log an ingest_run — otherwise the
        next call computes delta against the warmed cache and reports a false
        ``cache_hit_rate=100%``. :meth:`plan` (no model call) persists inline
        via :meth:`_persist_plan`; the read-only queries (:meth:`cost_delta`,
        :meth:`files_vs_cap`, :meth:`cost_and_files`) simply never call it
        (v0.2 fix: fix-cost-path-cache-pollution).

        v0.10 (m4_single_plan_entry): a separate ``_build_plan_readonly`` twin
        used to duplicate this body and claim the ingest path persisted here.
        Since v0.6 moved persistence out, one entry point serves both roles.
        """
        chunks = scan_repo(self.root, self.config)
        budget = TokenBudget(
            window=self.config.window, headroom=self.config.headroom
        )
        plan = build_shard_plan(chunks, budget, cache=self.cache)
        prompt = plan.to_prompt(self.config)
        return plan, prompt

    def _persist_plan(self, plan: ShardPlan) -> None:
        """Persist the plan's ingested file hashes + record an ingest run.

        v0.6 fix (fix-cache-polluted-on-failed-model-call): factored out of
        :meth:`_build_plan` so callers can gate persistence on a successful
        model call (see :meth:`ingest` / :meth:`query`). :meth:`plan` (no model
        call) calls this inline. Same persist semantics as before — same cache
        keys, same ``record_run`` shape; only the ORDERING moved.
        """
        # Persist cache keys so the next plan's delta shrinks.
        for chunk in plan.ordered_chunks():
            self.cache.put(
                chunk.hash, chunk.path, chunk.tokens, chunk.layer
            )
        # v0.4 fix (fix-cache-hits-chunk-vs-hash): compute hit/miss at the
        # CHUNK level (not hash level) so the ingest_runs ledger agrees with
        # the user-facing ShardPlan.cache_hit_rate. plan.files counts CHUNKS
        # while plan.delta is a set of HASHES; ``files - len(delta)`` over-
        # reports hits when chunks share a hash (duplicate-content files).
        cached = sum(1 for c in plan.ordered_chunks() if c.hash not in plan.delta)
        self.cache.record_run(
            files=plan.files,
            tokens=plan.total_tokens,
            cache_hits=cached,
            cache_misses=plan.files - cached,
        )

    def plan(self) -> PlanResult:
        """Build the cache-aware ShardPlan + render the ingest prompt.

        This is the "scan + order + fit to window" pass — no model call.
        The CLI's ``init`` calls this to show the plan summary; the MCP
        server's ``list_files`` calls a lighter variant (:meth:`list_files`).
        """
        plan, prompt = self._build_plan()
        # No model call to gate on (dry-run/read-only plan pass), so persist
        # inline — preserves the existing plan() contract (v0.6 fix).
        self._persist_plan(plan)
        return PlanResult(
            plan=plan,
            prompt=prompt,
            model=self.model.config.model,
            dry_run=self.model.config.effective_dry_run(),
        )

    def ingest(self) -> PlanResult:
        """Plan + call the model's ingest (context → ack)."""
        plan, prompt = self._build_plan()
        resp: ModelResponse = self.model.ingest(prompt)
        # v0.6 fix: persist ONLY after the model call succeeds — a failed
        # ingest (401 / exhausted retry budget) must not warm the cache or
        # record a run, mirroring IngestEngine.ingest_repo (ingest.py:970-977).
        self._persist_plan(plan)
        # Surface the model's ack through the result for the CLI.
        return PlanResult(
            plan=plan,
            prompt=prompt,
            model=resp.model,
            dry_run=resp.dry_run,
        )

    def query(self, question: str) -> QueryResult:
        """Repo-QA: plan + context + question → answer, one round-trip.

        This is the m1 benchmark primitive and the m2 MCP ``query_repo``
        tool. The whole repo's ingestible files are placed in-context,
        then the question is asked — one model call.
        """
        plan, prompt = self._build_plan()
        resp = self.model.query(prompt, question)
        # v0.6 fix: persist ONLY after the model call succeeds — a failed
        # query must not warm the cache or record a run (see :meth:`ingest`).
        self._persist_plan(plan)
        return QueryResult(
            question=question,
            answer=resp.content,
            files_in_context=plan.files,
            tokens_in_context=plan.total_tokens,
        )

    def list_files(self) -> FileListing:
        """List the files the budgeted ShardPlan would serve in-context.

        The m2 MCP ``list_files`` tool and CLI ``add`` preview. v0.11 fix
        (fix-list-files-token-budget): derived from the same non-persisting
        budgeted plan :meth:`query` serves (scan + TokenBudget fit), so files
        the budget skips are not reported as ingestible; only
        ``plan.ordered_chunks()`` are listed. Read-only: the cache lookup does
        not persist keys or record a run.
        """
        plan, _prompt = self._build_plan()
        files = [
            {
                "path": c.path,
                "tokens": c.tokens,
                "hash": c.hash,
                "layer": c.layer,
                "cached": self.cache.get(c.hash) is not None,
            }
            for c in plan.ordered_chunks()
        ]
        return FileListing(files, skipped=len(plan.skipped))

    def cost_delta(
        self,
        *,
        output_tokens: int = 1024,
    ) -> CostDelta:
        """Compute per-query token cost across models vs Claude Opus.

        Uses the planned repo's total tokens as the input-token count
        and the ShardPlan's stable_prefix tokens as the cached-prefix
        portion (DeepSeek V4's prefix-cache discount applies there).

        Read-only: does NOT persist cache keys or record a run (v0.2 fix),
        so a ``ctxfeed cost`` query cannot pollute the cache_hit metric.
        """
        plan, _prompt = self._build_plan()
        return compute_cost_delta(
            input_tokens=plan.total_tokens,
            output_tokens=output_tokens,
            cached_prefix_tokens=plan.stable_prefix_tokens,
        )

    def files_vs_cap(self) -> dict:
        """The first "star-able" number: files accepted vs ChatGPT's cap.

        Read-only: does NOT persist cache keys or record a run (v0.2 fix).
        """
        plan, _prompt = self._build_plan()
        return {
            "files_accepted": plan.files,
            "chatgpt_cap": CHATGPT_FILE_CAP,
            "ratio": round(plan.files / CHATGPT_FILE_CAP, 1) if CHATGPT_FILE_CAP else 0.0,
            "over_cap": plan.files > CHATGPT_FILE_CAP,
        }

    def cost_and_files(
        self,
        *,
        output_tokens: int = 1024,
    ) -> tuple[CostDelta, dict]:
        """Compute both cost-delta and files-vs-cap from ONE non-persisting pass.

        v0.2 fix: the CLI ``cost`` command and the MCP ``cost_delta`` tool used
        to call ``cost_delta()`` then ``files_vs_cap()``, each rebuilding (scan
        + tokenize + hash + centrality-rank) the plan and persisting cache keys
        twice. This single-pass read-only method computes both numbers from one
        plan without mutating the cache.
        """
        plan, _prompt = self._build_plan()
        delta = compute_cost_delta(
            input_tokens=plan.total_tokens,
            output_tokens=output_tokens,
            cached_prefix_tokens=plan.stable_prefix_tokens,
        )
        fv = {
            "files_accepted": plan.files,
            "chatgpt_cap": CHATGPT_FILE_CAP,
            "ratio": round(plan.files / CHATGPT_FILE_CAP, 1) if CHATGPT_FILE_CAP else 0.0,
            "over_cap": plan.files > CHATGPT_FILE_CAP,
        }
        return delta, fv

    def close(self) -> None:
        self.cache.close()

    def __enter__(self) -> "CachePlan":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
