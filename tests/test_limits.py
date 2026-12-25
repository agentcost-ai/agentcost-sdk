"""Runtime limits: the project's guardrails and budget applied before a call."""

import json
import time

import pytest

from agentcost import limits
from agentcost.limits import LimitReached, LimitsEngine
from agentcost import trace as trace_context

MODEL = "gpt-4o-mini"
CHEAP = "gpt-4.1-nano"


def _policy(**overrides):
    policy = {
        "version": "v1",
        "fail_mode": "open",
        "paused_agents": [],
        "guardrails": [],
        "tool_tags": {},
        "budget": {"mode": "off", "exhausted": False, "spend_mtd_usd": 0.0, "budget_usd": None},
    }
    policy.update(overrides)
    return policy


def _rail(**overrides):
    rail = {
        "agent_name": "worker",
        "enabled": True,
        "allowed_tools": None,
        "read_only": False,
        "allowed_models": None,
        "max_tool_calls_per_run": None,
        "max_cost_per_run_usd": None,
        "mode": "observe",
        "fallback_model": None,
    }
    rail.update(overrides)
    return rail


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTCOST_HOME", str(tmp_path))
    yield
    limits.set_engine(None)


def _engine(policy, records=None, reported=None):
    records = records if records is not None else []
    engine = LimitsEngine(
        api_key="sk_test",
        project_id="proj",
        base_url="http://limits.invalid",
        emit=records.append,
        fetcher=lambda: policy,
        tool_reporter=lambda agent, names: (reported if reported is not None else []).append((agent, names)),
    )
    assert engine.refresh()
    limits.set_engine(engine)
    return engine


# ── The OpenAI path, end to end against a mocked transport ────────────


class Provider:
    def __init__(self):
        self.models = []

    def __call__(self, request):
        import httpx

        body = json.loads(request.content.decode())
        self.models.append(body["model"])
        return httpx.Response(
            200,
            json={
                "id": "1", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )


@pytest.fixture
def openai_call():
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    from openai import OpenAI

    from agentcost.openai_interceptor import OpenAIInterceptor

    provider, events = Provider(), []

    def record(event):
        engine = limits.get_engine()
        if engine is not None:
            engine.on_event(event)
        events.append(event)

    interceptor = OpenAIInterceptor(record)
    assert interceptor.start()
    client = OpenAI(api_key="test", base_url="https://api.openai.com/v1",
                    http_client=httpx.Client(transport=httpx.MockTransport(provider)))

    def call(model=MODEL, **kwargs):
        return client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "hi"}], **kwargs
        )

    from agentcost.tracker import _agent_name_var

    token = _agent_name_var.set("worker")
    try:
        yield call, provider, events
    finally:
        _agent_name_var.reset(token)
        interceptor.stop()


def test_observe_lets_the_call_run_and_records_the_decision(openai_call):
    call, provider, events = openai_call
    _engine(_policy(guardrails=[_rail(allowed_models=["o3"])]))

    call()

    assert provider.models == [MODEL]
    (event,) = events
    decision = event["metadata"]["limit_decision"]
    assert (decision["rule"], decision["action"]) == ("model", "observed")


def test_block_refuses_before_the_provider_is_called(openai_call):
    call, provider, events = openai_call
    records = []
    _engine(_policy(guardrails=[_rail(allowed_models=["o3"], mode="block")]), records)

    with pytest.raises(LimitReached) as caught:
        call()

    assert provider.models == []
    assert events == []
    assert caught.value.rule == "model" and caught.value.retryable is False
    (record,) = records
    decision = record["metadata"]["limit_decision"]
    assert decision["action"] == "blocked" and decision["standalone"] is True
    # The tracking guard was released: the next allowed call is still tracked.
    limits.set_engine(None)
    call()
    assert len(events) == 1


def test_downgrade_sends_the_fallback_model(openai_call):
    call, provider, events = openai_call
    _engine(_policy(guardrails=[_rail(allowed_models=[CHEAP], mode="downgrade", fallback_model=CHEAP)]))

    call(model="gpt-4o")

    assert provider.models == [CHEAP]
    (event,) = events
    assert event["model"] == CHEAP
    decision = event["metadata"]["limit_decision"]
    assert decision["action"] == "downgraded"
    assert (decision["model"], decision["fallback_model"]) == ("gpt-4o", CHEAP)
    assert decision["cost_avoided_usd"] >= 0


def test_a_paused_agent_is_refused_whatever_its_rule_says(openai_call):
    call, provider, _ = openai_call
    _engine(_policy(paused_agents=["worker"], guardrails=[_rail(mode="observe")]))
    with pytest.raises(LimitReached) as caught:
        call()
    assert caught.value.rule == "paused"
    assert provider.models == []


def test_spent_budget_switches_model_when_a_fallback_is_set(openai_call):
    call, provider, _ = openai_call
    budget = {"mode": "hard_cap", "exhausted": True, "fallback_model": CHEAP}
    _engine(_policy(budget=budget))
    call()
    assert provider.models == [CHEAP]


def test_spent_budget_without_a_fallback_refuses(openai_call):
    call, provider, _ = openai_call
    _engine(_policy(budget={"mode": "hard_cap", "exhausted": True}))
    with pytest.raises(LimitReached) as caught:
        call()
    assert caught.value.rule == "budget"
    assert provider.models == []


@pytest.mark.parametrize("mode", ["observe", "warn", "downgrade"])
@pytest.mark.parametrize("budget", [
    {"mode": "hard_cap", "exhausted": True},
    {"mode": "hard_cap", "budget_usd": 1.0, "spend_mtd_usd": 0.9},
])
def test_model_decision_cannot_override_budget(mode, budget):
    records = []
    rail = _rail(mode=mode, allowed_models=[CHEAP], fallback_model=CHEAP)
    engine = _engine(_policy(budget=budget, guardrails=[rail]), records)
    engine.on_event({"cost": 0.2})
    with pytest.raises(LimitReached) as caught:
        engine.check_call("worker", MODEL)
    assert caught.value.rule == "budget"
    assert [r["metadata"]["limit_decision"]["action"] for r in records] == ["blocked"]


def test_budget_fallback_obeys_agent_limits():
    budget = {"mode": "hard_cap", "exhausted": True, "fallback_model": CHEAP}
    rail = _rail(mode="block", allowed_models=[MODEL], max_cost_per_run_usd=0.01)
    engine = _engine(_policy(budget=budget, guardrails=[rail]))
    with pytest.raises(LimitReached) as caught:
        engine.check_call("worker", MODEL)
    assert caught.value.rule == "budget"
    rail["allowed_models"].append(CHEAP)
    with trace_context.workflow("job"):
        engine.on_event({"cost": 1, "trace_id": trace_context.current_trace_id()})
        with pytest.raises(LimitReached) as caught:
            engine.check_call("worker", MODEL)
        assert caught.value.rule == "run_cost"
    with pytest.raises(LimitReached):
        limits.gate("worker", MODEL, {})


def test_spend_since_the_last_fetch_counts_toward_the_budget():
    engine = _engine(_policy(budget={"mode": "hard_cap", "exhausted": False,
                                     "budget_usd": 1.0, "spend_mtd_usd": 0.9}))
    engine.check_call("worker", MODEL)  # under budget
    engine.on_event({"cost": 0.2, "metadata": {}})
    with pytest.raises(LimitReached):
        engine.check_call("worker", MODEL)


def test_subscription_usage_never_counts_toward_the_budget():
    engine = _engine(_policy(budget={"mode": "hard_cap", "exhausted": False,
                                     "budget_usd": 1.0, "spend_mtd_usd": 0.9}))
    engine.on_event({"cost": 5.0, "metadata": {"billing": "subscription"}})
    assert engine.check_call("worker", MODEL) == MODEL


def test_run_cost_limit_judges_the_run_so_far():
    engine = _engine(_policy(guardrails=[_rail(max_cost_per_run_usd=0.5, mode="block")]))
    with trace_context.workflow("triage") as trace_id:
        engine.check_call("worker", MODEL)
        engine.on_event({"cost": 0.6, "trace_id": trace_id, "metadata": {}})
        with pytest.raises(LimitReached) as caught:
            engine.check_call("worker", MODEL)
    assert caught.value.rule == "run_cost"
    # Outside any run there is nothing to add up.
    assert engine.check_call("worker", MODEL) == MODEL


def test_tool_outside_the_allowed_list_is_refused_before_it_runs():
    records = []
    _engine(_policy(guardrails=[_rail(allowed_tools=["web_search"], mode="block")]), records)
    import agentcost
    from agentcost.tracker import _agent_name_var

    ran = []
    token = _agent_name_var.set("worker")
    try:
        with pytest.raises(LimitReached) as caught:
            with agentcost.track_costs.tool("send_email"):
                ran.append(True)
        with agentcost.track_costs.tool("web_search"):
            ran.append("search")
    finally:
        _agent_name_var.reset(token)
    assert caught.value.rule == "tool"
    assert ran == ["search"]
    assert records[0]["metadata"]["limit_decision"]["action"] == "blocked"


def test_tool_rules_in_observe_mode_only_record():
    records = []
    _engine(_policy(guardrails=[_rail(read_only=True)], tool_tags={"send_email": "write"}), records)
    limits.before_tool("worker", "send_email")
    decision = records[0]["metadata"]["limit_decision"]
    assert (decision["rule"], decision["action"]) == ("read_only", "observed")


def test_tool_call_limit_counts_per_run():
    _engine(_policy(guardrails=[_rail(max_tool_calls_per_run=2, mode="block")]))
    with trace_context.workflow("triage"):
        limits.before_tool("worker", "a")
        limits.before_tool("worker", "b")
        with pytest.raises(LimitReached) as caught:
            limits.before_tool("worker", "c")
    assert caught.value.rule == "tool_calls"


def test_no_policy_allows_unless_the_project_fails_closed():
    engine = LimitsEngine("sk", "proj", "http://x", emit=lambda r: None, fetcher=lambda: None)
    assert engine.check_call("worker", MODEL) == MODEL

    closed = _engine(_policy(fail_mode="closed"))
    closed._fetched_at = time.time() - limits.STALE_SECONDS - 1
    with pytest.raises(LimitReached) as caught:
        closed.check_call("worker", MODEL)
    assert caught.value.rule == "policy"


def test_a_call_path_that_cannot_switch_model_warns_instead():
    _engine(_policy(guardrails=[_rail(allowed_models=[CHEAP], mode="downgrade", fallback_model=CHEAP)]))
    with pytest.warns(RuntimeWarning):
        assert limits.gate("worker", "gpt-4o", {}, "", can_downgrade=False) == "gpt-4o"
    assert limits._decision_var.get()["action"] == "warned"


def test_tools_are_reported_once_per_new_set():
    reported = []
    engine = _engine(_policy(), reported=reported)
    tools = [{"type": "function", "function": {"name": "web_search"}}]
    engine.check_call("worker", MODEL, {"tools": tools})
    engine.check_call("worker", MODEL, {"tools": tools})
    engine.check_call("worker", MODEL, {"tools": tools + [{"name": "send_email"}]})
    for _ in range(50):
        if len(reported) >= 2:
            break
        time.sleep(0.02)
    assert reported == [("worker", ["web_search"]), ("worker", ["send_email", "web_search"])]


def test_the_last_policy_is_used_by_a_fresh_process(tmp_path):
    _engine(_policy(paused_agents=["worker"]))
    limits.set_engine(None)
    fresh = LimitsEngine("sk_test", "proj", "http://limits.invalid", emit=lambda r: None,
                         fetcher=lambda: None)
    with pytest.raises(LimitReached):
        fresh.check_call("worker", MODEL)


def test_local_mode_and_limits_false_install_no_engine():
    import agentcost

    agentcost.track_costs.init(local_mode=True)
    assert limits.get_engine() is None
    agentcost.track_costs.shutdown()


def test_a_304_keeps_the_policy_and_its_spend(tmp_path, monkeypatch):
    import requests
    from agentcost import limits as L

    monkeypatch.setenv("AGENTCOST_HOME", str(tmp_path))
    policy = {"version": "v1", "guardrails": [], "budget": {}, "paused_agents": []}
    answers = [policy]
    engine = L.LimitsEngine("sk", "proj", "http://x", emit=lambda e: None,
                            fetcher=lambda: answers.pop(0))
    assert engine.refresh()
    engine._spend_since_fetch = 1.5
    seen_at = engine._fetched_at

    answers.append(L.UNCHANGED)
    assert engine.refresh()
    assert engine.policy() == policy
    assert engine._spend_since_fetch == 1.5 and engine._fetched_at >= seen_at

    headers = {}

    class R:
        status_code = 304
        ok = False

    monkeypatch.setattr(requests, "get", lambda url, headers=None, timeout=None: headers_seen(headers) or R())

    def headers_seen(h):
        headers.update(h)

    assert engine._fetch_http() is L.UNCHANGED
    assert headers["If-None-Match"] == '"v1"'
