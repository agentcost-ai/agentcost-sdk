"""
Runtime limits: the project's guardrails and budget, applied before a call.

The dashboard decides what an agent may do; this module is where that is
enforced, in the process that pays for the call (docs/RUNTIME_LIMITS.md in the
backend). It holds the project's policy from ``GET /v1/guardrails/policy`` in
memory, refreshes it in the background, and answers every question locally:
a decision never waits on the network.

For each rule an agent breaks, the rule's mode says what happens:

- ``observe``: the call runs; the decision is recorded.
- ``warn``: the call runs; a warning is logged once per agent and rule.
- ``block``: the call does not run; :class:`LimitReached` is raised.
- ``downgrade``: the call runs on the rule's fallback model instead.

A paused agent is always blocked. Every decision travels in the event's
``metadata.limit_decision``; a blocked call sends a record of its own, which
the server stores as a decision and never as usage.

Without a current policy (never fetched, or older than a day) calls are
allowed, unless the project chose to fail closed.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import threading
import time
import uuid
import warnings
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("agentcost.limits")

POLL_SECONDS = 60.0
STALE_SECONDS = 24 * 3600.0
# Output tokens assumed for a call that sets no max: enough that a run-cost
# limit is not blind to output, small enough not to refuse calls on a guess.
DEFAULT_OUTPUT_ESTIMATE = 500
MAX_RUNS_HELD = 2000


class LimitReached(RuntimeError):
    """Raised instead of making a call (or running a tool) that the project's
    limits refuse.

    Not retryable: a framework retry loop that sees it should stop, because
    the same call will be refused again until the limit or the rule changes.
    """

    retryable = False

    def __init__(
        self,
        rule: str,
        detail: str,
        agent_name: str,
        model: Optional[str] = None,
        tool_name: Optional[str] = None,
    ):
        super().__init__(f"AgentCost limit reached ({rule}): {detail}")
        self.rule = rule
        self.detail = detail
        self.agent_name = agent_name
        self.model = model
        self.tool_name = tool_name


# The decision taken for the call now in flight, read once by the event the
# call produces (``on_event``). A ContextVar, so concurrent calls in threads or
# asyncio tasks never see each other's decision.
_decision_var: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "_agentcost_limit_decision", default=None
)

# What the fetcher returns for a 304: the held policy is still current.
UNCHANGED: Dict[str, Any] = {"__unchanged__": True}

_engine: Optional["LimitsEngine"] = None


def get_engine() -> Optional["LimitsEngine"]:
    return _engine


def set_engine(engine: Optional["LimitsEngine"]) -> None:
    global _engine
    if _engine is not None and _engine is not engine:
        _engine.stop()
    _engine = engine


def _home() -> Path:
    return Path(os.environ.get("AGENTCOST_HOME") or Path.home() / ".agentcost")


def _max_output_tokens(kwargs: Dict[str, Any]) -> int:
    for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        value = kwargs.get(key)
        if isinstance(value, int) and value > 0:
            return value
    config = kwargs.get("config")  # google-genai
    value = getattr(config, "max_output_tokens", None) if config is not None else None
    if isinstance(value, int) and value > 0:
        return value
    return DEFAULT_OUTPUT_ESTIMATE


def tool_names(kwargs: Dict[str, Any]) -> list:
    """Names of the tools a request offers the model. Names only."""
    names = []
    for tool in kwargs.get("tools") or []:
        name = None
        if isinstance(tool, dict):
            fn = tool.get("function")
            name = (fn or {}).get("name") if isinstance(fn, dict) else tool.get("name")
        else:
            name = getattr(tool, "name", None)
            fn = getattr(tool, "function", None)
            if name is None and fn is not None:
                name = getattr(fn, "name", None)
        if isinstance(name, str) and name:
            names.append(name)
    return names


class LimitsEngine:
    """Holds the policy and takes every decision. One per initialized tracker."""

    def __init__(
        self,
        api_key: str,
        project_id: str,
        base_url: str,
        emit: Callable[[Dict[str, Any]], None],
        debug: bool = False,
        poll_seconds: float = POLL_SECONDS,
        fetcher: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        tool_reporter: Optional[Callable[[str, list], None]] = None,
    ):
        self.api_key = api_key
        self.project_id = project_id
        self.base_url = base_url.rstrip("/")
        self.emit = emit
        self.debug = debug
        self.poll_seconds = poll_seconds
        self._fetcher = fetcher or self._fetch_http
        self._report_tools = tool_reporter or self._report_tools_http
        self._lock = threading.Lock()
        self._policy: Optional[Dict[str, Any]] = None
        self._fetched_at = 0.0
        # Metered spend this process has recorded since the policy's figures.
        self._spend_since_fetch = 0.0
        # trace_id -> {"cost": float, "tool_calls": int}
        self._runs: "OrderedDict[str, Dict[str, float]]" = OrderedDict()
        self._warned: set = set()
        self._reported_tools: Dict[str, frozenset] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._load_cache()

    # ── Policy ────────────────────────────────────────────────────────

    def _cache_path(self) -> Path:
        safe = "".join(ch for ch in self.project_id if ch.isalnum() or ch == "-") or "project"
        return _home() / f"limits-{safe}.json"

    def _load_cache(self) -> None:
        """Start from the last policy this machine saw, so the first calls of
        a fresh process are judged before the first fetch returns."""
        try:
            held = json.loads(self._cache_path().read_text(encoding="utf-8"))
            if held.get("base_url") == self.base_url and isinstance(held.get("policy"), dict):
                self._policy = held["policy"]
                self._fetched_at = float(held.get("at", 0))
        except (OSError, ValueError, TypeError):
            pass

    def _save_cache(self) -> None:
        try:
            path = self._cache_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"at": self._fetched_at, "base_url": self.base_url, "policy": self._policy}),
                encoding="utf-8",
            )
            os.replace(tmp, path)
        except OSError:
            pass  # A cache is a convenience; enforcement works without it.

    def _fetch_http(self) -> Optional[Dict[str, Any]]:
        import requests

        headers = {"Authorization": f"Bearer {self.api_key}"}
        with self._lock:
            version = (self._policy or {}).get("version")
        if version:
            headers["If-None-Match"] = f'"{version}"'
        try:
            response = requests.get(
                f"{self.base_url}/v1/guardrails/policy", headers=headers, timeout=10
            )
            if response.status_code == 304:
                return UNCHANGED
            if response.ok:
                body = response.json()
                return body if isinstance(body, dict) else None
        except (requests.RequestException, ValueError):
            pass
        return None

    def refresh(self) -> bool:
        policy = self._fetcher()
        if policy is UNCHANGED:
            # Still current: only the clock moves. Spend recorded here since
            # the last full policy keeps counting against its figures.
            with self._lock:
                if self._policy is None:
                    return False
                self._fetched_at = time.time()
            self._save_cache()
            return True
        if not isinstance(policy, dict):
            return False
        with self._lock:
            self._policy = policy
            self._fetched_at = time.time()
            self._spend_since_fetch = 0.0
        self._save_cache()
        if self.debug:
            print(f"[AgentCost] Limits policy {policy.get('version') or ''} loaded")
        return True

    def start(self) -> None:
        if self._thread is not None:
            return

        def loop() -> None:
            while not self._stop.is_set():
                self.refresh()
                self._stop.wait(self.poll_seconds)

        self._thread = threading.Thread(target=loop, name="agentcost-limits", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def policy(self) -> Optional[Dict[str, Any]]:
        """The policy to decide from, or None when there is none current."""
        with self._lock:
            if self._policy is None or time.time() - self._fetched_at > STALE_SECONDS:
                return None
            return self._policy

    def _fails_closed(self) -> bool:
        with self._lock:
            return bool(self._policy) and self._policy.get("fail_mode") == "closed"

    @staticmethod
    def _rail(policy: Dict[str, Any], agent: str) -> Optional[Dict[str, Any]]:
        for rail in policy.get("guardrails") or []:
            if rail.get("agent_name") == agent and rail.get("enabled", True):
                return rail
        return None

    # ── Decisions ─────────────────────────────────────────────────────

    def _estimate(self, model: str, kwargs: Dict[str, Any], input_text: str) -> float:
        try:
            from .cost_calculator import calculate_cost
            from .token_counter import TokenCounter

            tokens_in = TokenCounter.count_tokens(input_text or "", model)
            return float(calculate_cost(model, tokens_in, _max_output_tokens(kwargs)))
        except Exception:
            return 0.0

    def check_call(
        self,
        agent: str,
        model: str,
        kwargs: Optional[Dict[str, Any]] = None,
        input_text: str = "",
        can_downgrade: bool = True,
    ) -> str:
        """Judge a provider call before it is made.

        Returns the model to call: ``model`` itself, or a fallback when a rule
        downgrades the call. Raises :class:`LimitReached` when a rule blocks
        it. Never raises anything else: a fault here allows the call.
        """
        kwargs = kwargs or {}
        _decision_var.set(None)
        try:
            self._maybe_report_tools(agent, kwargs)
            policy = self.policy()
            if policy is None:
                if self._fails_closed():
                    self._block("policy", "no current limits policy, and the project fails closed",
                                agent, model, 0.0)
                return model

            estimate = self._estimate(model, kwargs, input_text)

            if agent in (policy.get("paused_agents") or []):
                self._block("paused", f"agent '{agent}' is paused in AgentCost", agent, model, estimate)

            rail = self._rail(policy, agent)
            allowed = (rail or {}).get("allowed_models")
            mode = (rail or {}).get("mode")
            outside = allowed is not None and model not in allowed
            if outside and mode == "block":
                self._block("model", f"{model} is not among the models '{agent}' may use",
                            agent, model, estimate)

            # Only the project's own fallback can authorize spend past the cap.
            # A non-blocking model decision must never short-circuit this check.
            budget = policy.get("budget") or {}
            fallback = None
            if budget.get("mode") == "hard_cap" and self._budget_spent(budget):
                fallback = budget.get("fallback_model")
                detail = "the project's monthly budget is spent"
                if (not fallback or fallback == model or not can_downgrade
                        or (mode in ("block", "downgrade") and allowed is not None and fallback not in allowed)):
                    self._block("budget", detail, agent, model, estimate)
            elif outside:
                return self._act(
                    rail, "model", f"{model} is not among the models '{agent}' may use",
                    agent, model, kwargs, input_text, estimate, can_downgrade,
                )

            if rail and rail.get("max_cost_per_run_usd") and (not fallback or mode == "block"):
                run = self._run()
                projected = self._estimate(fallback, kwargs, input_text) if fallback else estimate
                if run is not None and run["cost"] + projected > float(rail["max_cost_per_run_usd"]):
                    return self._act(
                        rail, "run_cost",
                        f"this run would pass its ${float(rail['max_cost_per_run_usd']):.2f} limit "
                        f"(${run['cost']:.4f} spent, about ${projected:.4f} for this call)",
                        agent, model, kwargs, input_text, estimate, can_downgrade,
                    )
            if fallback:
                return self._downgrade("budget", detail, agent, model, fallback, kwargs,
                                       input_text, estimate)
            return model
        except LimitReached:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            if self.debug:
                print(f"[AgentCost] Limits check skipped: {exc}")
            return model

    def check_tool(self, agent: str, tool_name: str) -> None:
        """Judge a tool before it runs (``track_costs.tool``). Raises
        :class:`LimitReached` when blocked; otherwise records any decision."""
        try:
            policy = self.policy()
            run = self._run()
            if run is not None:
                run["tool_calls"] += 1
            if policy is None:
                if self._fails_closed():
                    self._block("policy", "no current limits policy, and the project fails closed",
                                agent, None, 0.0, tool_name=tool_name)
                return
            if agent in (policy.get("paused_agents") or []):
                self._block("paused", f"agent '{agent}' is paused in AgentCost", agent, None, 0.0,
                            tool_name=tool_name)
            rail = self._rail(policy, agent)
            if rail is None:
                return
            tags = policy.get("tool_tags") or {}
            allowed = rail.get("allowed_tools")
            if allowed is not None and tool_name not in allowed:
                rule, detail = "tool", f"'{tool_name}' is not among the tools '{agent}' may use"
            elif rail.get("read_only") and tags.get(tool_name) == "write":
                rule, detail = "read_only", f"'{tool_name}' writes, and '{agent}' is read-only"
            elif (
                rail.get("max_tool_calls_per_run")
                and run is not None
                and run["tool_calls"] > int(rail["max_tool_calls_per_run"])
            ):
                rule = "tool_calls"
                detail = f"this run has used its {int(rail['max_tool_calls_per_run'])} tool calls"
            else:
                return
            mode = rail.get("mode") or "observe"
            # A tool has no cheaper model to switch to.
            if mode in ("block", "downgrade"):
                self._block(rule, detail, agent, None, 0.0, tool_name=tool_name)
            self._record_standalone(rule, "warned" if mode == "warn" else "observed", detail,
                                    agent, tool_name=tool_name)
            if mode == "warn":
                self._warn_once(agent, rule, detail)
        except LimitReached:
            raise
        except Exception:  # pragma: no cover - defensive
            return

    def _budget_spent(self, budget: Dict[str, Any]) -> bool:
        if budget.get("exhausted"):
            return True
        limit = budget.get("budget_usd")
        if not limit:
            return False
        with self._lock:
            local = self._spend_since_fetch
        return float(budget.get("spend_mtd_usd") or 0.0) + local >= float(limit)

    def _act(self, rail, rule, detail, agent, model, kwargs, input_text, estimate, can_downgrade) -> str:
        mode = rail.get("mode") or "observe"
        if mode == "block":
            self._block(rule, detail, agent, model, estimate)
        if mode == "downgrade":
            fallback = rail.get("fallback_model")
            if fallback and fallback != model and can_downgrade:
                return self._downgrade(rule, detail, agent, model, fallback, kwargs, input_text, estimate)
            # Nowhere to switch to (no fallback, or a call path that cannot
            # change model): let it run and say so, rather than refuse a call
            # nobody asked to refuse.
            mode = "warn"
            detail += " (could not switch model here)"
        action = "warned" if mode == "warn" else "observed"
        _decision_var.set({"rule": rule, "action": action, "detail": detail})
        if mode == "warn":
            self._warn_once(agent, rule, detail)
        return model

    def _downgrade(self, rule, detail, agent, model, fallback, kwargs, input_text, estimate) -> str:
        cheaper = self._estimate(fallback, kwargs, input_text)
        _decision_var.set({
            "rule": rule,
            "action": "downgraded",
            "model": model,
            "fallback_model": fallback,
            "cost_avoided_usd": round(max(estimate - cheaper, 0.0), 6),
            "detail": f"{detail}; switched to {fallback}",
        })
        if self.debug:
            print(f"[AgentCost] {agent}: {detail}; calling {fallback} instead of {model}")
        return fallback

    def _block(self, rule, detail, agent, model, estimate, tool_name=None) -> None:
        self._record_standalone(rule, "blocked", detail, agent, model=model, tool_name=tool_name,
                                cost_avoided=estimate)
        raise LimitReached(rule, detail, agent, model=model, tool_name=tool_name)

    def _record_standalone(self, rule, action, detail, agent, model=None, tool_name=None,
                           cost_avoided: float = 0.0) -> None:
        """A decision with no call of its own: a refused call, or a tool
        decision. The server stores it as a decision, never as usage."""
        record = {
            "event_id": uuid.uuid4().hex,
            "agent_name": agent,
            "model": model or "none",
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cost": 0.0,
            "latency_ms": 0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "success": action != "blocked",
            "metadata": {
                "limit_decision": {
                    "rule": rule,
                    "action": action,
                    "detail": detail,
                    "model": model,
                    "tool_name": tool_name,
                    "cost_avoided_usd": round(cost_avoided, 6),
                    "standalone": True,
                }
            },
        }
        if tool_name:
            record["tool_name"] = tool_name
        try:
            self.emit(record)
        except Exception:
            pass

    def _warn_once(self, agent: str, rule: str, detail: str) -> None:
        key = (agent, rule)
        if key in self._warned:
            return
        self._warned.add(key)
        message = f"AgentCost limit ({rule}) for '{agent}': {detail}. The call ran."
        logger.warning(message)
        warnings.warn(message, RuntimeWarning, stacklevel=4)

    # ── Accounting ────────────────────────────────────────────────────

    def _run(self) -> Optional[Dict[str, float]]:
        from . import trace as trace_context

        trace_id = trace_context.current_trace_id()
        if not trace_id:
            return None
        with self._lock:
            run = self._runs.get(trace_id)
            if run is None:
                run = {"cost": 0.0, "tool_calls": 0}
                self._runs[trace_id] = run
                while len(self._runs) > MAX_RUNS_HELD:
                    self._runs.popitem(last=False)
            return run

    def on_event(self, event: Dict[str, Any]) -> None:
        """Every event the tracker records passes through here: attach the
        decision taken for its call, and count its cost toward the run and the
        budget. Standalone decision records already carry theirs."""
        meta = event.get("metadata") or {}
        if isinstance(meta, dict) and "limit_decision" in meta:
            return
        decision = _decision_var.get(None)
        if decision is not None:
            _decision_var.set(None)
            event["metadata"] = {**(meta if isinstance(meta, dict) else {}), "limit_decision": decision}
        cost = float(event.get("cost") or 0.0)
        if cost <= 0:
            return
        billing = (meta or {}).get("billing") if isinstance(meta, dict) else None
        with self._lock:
            if billing != "subscription":
                self._spend_since_fetch += cost
            trace_id = event.get("trace_id")
            if trace_id:
                run = self._runs.setdefault(trace_id, {"cost": 0.0, "tool_calls": 0})
                run["cost"] += cost

    # ── Tool inventory ────────────────────────────────────────────────

    def _maybe_report_tools(self, agent: str, kwargs: Dict[str, Any]) -> None:
        names = tool_names(kwargs)
        if not names:
            return
        known = frozenset(names)
        with self._lock:
            if self._reported_tools.get(agent, frozenset()) >= known:
                return
            self._reported_tools[agent] = self._reported_tools.get(agent, frozenset()) | known
            names = sorted(self._reported_tools[agent])
        threading.Thread(
            target=self._report_tools, args=(agent, names), name="agentcost-tools", daemon=True
        ).start()

    def _report_tools_http(self, agent: str, names: list) -> None:
        import requests

        try:
            requests.post(
                f"{self.base_url}/v1/guardrails/tools",
                json={"agent_name": agent, "tools": names},
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=10,
            )
        except requests.RequestException:
            pass


# ── Entry points the interceptors and tracker call ──────────────────────


def before_call(
    agent: str,
    model: str,
    kwargs: Optional[Dict[str, Any]] = None,
    input_text: str = "",
    can_downgrade: bool = True,
) -> str:
    """The model to call, after the project's limits. Raises LimitReached."""
    engine = _engine
    if engine is None or not model:
        return model
    return engine.check_call(agent, model, kwargs, input_text, can_downgrade)


def before_tool(agent: str, tool_name: str) -> None:
    engine = _engine
    if engine is not None:
        engine.check_tool(agent, tool_name)


def gate(
    agent: str,
    model: str,
    kwargs: Dict[str, Any],
    input_text: str = "",
    token: Any = None,
    can_downgrade: bool = True,
) -> str:
    """What an interceptor calls before the provider call.

    Applies the limits and returns the model to call; when a rule switches the
    model, ``kwargs["model"]`` is updated too, so the request itself changes.
    On a refusal, releases the interceptor's tracking guard (``token``) before
    re-raising, since the interceptor's own ``finally`` has not been entered.
    """
    engine = _engine
    if engine is None or not isinstance(model, str) or not model:
        return model
    try:
        allowed = engine.check_call(agent, model, kwargs, input_text, can_downgrade and "model" in kwargs)
    except LimitReached:
        if token is not None:
            from ._reentrancy import exit_tracking

            exit_tracking(token)
        raise
    if allowed != model:
        kwargs["model"] = allowed
    return allowed
