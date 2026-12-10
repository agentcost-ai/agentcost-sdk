"""
OpenAI-compatible gateways: what an intercepted call records about itself.

Covers the generic (not gateway-specific) guarantees an application gets when
its OpenAI client points somewhere other than api.openai.com:

- every event carries an idempotency key, minted once and stable across retries
- the requested model stays the priced ``model``; what the endpoint reported
  serving, and its id for the call, go in metadata
- the gateway host is recorded, OpenAI's own host is not
- ``usage_source`` says whether token counts are real, estimated or absent
- an endpoint that refuses the injected ``stream_options`` is retried once
  without it, and unrelated errors are never resent

Everything runs the real openai client against httpx.MockTransport.
"""

import asyncio
import json
import re
import time

import pytest

openai = pytest.importorskip("openai")
httpx = pytest.importorskip("httpx")

from agentcost import track_costs
from agentcost.batcher import HybridBatcher

GATEWAY = "https://gateway.example/v1"
OPENAI = "https://api.openai.com/v1"
REQUESTED = "gpt-5.6-sol"
SERVED = "gpt-5.6-sol-2026-09-01"
PROMPT = "confidential prompt text 7f3a"
API_KEY = "sk-test-secret-0001"
UUID_HEX = re.compile(r"^[0-9a-f]{32}$")


# ── Fake endpoint ─────────────────────────────────────────────────────────

def _completion(usage=True, model=SERVED, rid="chatcmpl-abc123"):
    body = {
        "id": rid, "object": "chat.completion", "created": 1, "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "Hello there"}}],
    }
    if usage:
        body["usage"] = {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15,
                         "prompt_tokens_details": {"cached_tokens": 4}}
    return body


def _sse(include_usage, content="Hello there"):
    base = {"id": "chatcmpl-s1", "object": "chat.completion.chunk", "created": 1, "model": SERVED}
    chunks = []
    if content:
        chunks.append({**base, "choices": [{"index": 0, "delta": {"content": content},
                                            "finish_reason": None}]})
    chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    if include_usage:
        chunks.append({**base, "choices": [],
                       "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}})
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def _responses_body(usage=True):
    body = {
        "id": "resp_789", "object": "response", "created_at": 1, "model": SERVED,
        "status": "completed", "output": [], "parallel_tool_calls": False,
        "tool_choice": "auto", "tools": [],
    }
    if usage:
        body["usage"] = {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15,
                         "input_tokens_details": {"cached_tokens": 0},
                         "output_tokens_details": {"reasoning_tokens": 0}}
    return body


def _responses_sse():
    events = [
        {"type": "response.created", "sequence_number": 0,
         "response": _responses_body(usage=False)},
        # A non-terminal event with an id of its own that must not be taken
        # for the call's id.
        {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0,
         "item": {"id": "msg_item_1", "type": "message", "role": "assistant",
                  "status": "in_progress", "content": []}},
        {"type": "response.completed", "sequence_number": 2, "response": _responses_body()},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


class Endpoint:
    """Programmable OpenAI-compatible endpoint that records what it was sent."""

    def __init__(self, usage=True, honour_stream_options=True, reject_stream_options=None,
                 error=None, content="Hello there"):
        self.usage = usage
        self.honour_stream_options = honour_stream_options
        # (status, message) returned whenever stream_options is present
        self.reject_stream_options = reject_stream_options
        # (status, message) returned for every request
        self.error = error
        self.content = content
        self.requests = []

    def __call__(self, request):
        body = json.loads(request.content) if request.content else {}
        self.requests.append(body)
        if self.error:
            status, message = self.error
            return httpx.Response(status, json={"error": {"message": message, "type": "x"}})
        if request.url.path.endswith("/responses"):
            if body.get("stream"):
                return httpx.Response(200, text=_responses_sse(),
                                      headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json=_responses_body())
        if body.get("stream"):
            if self.reject_stream_options and "stream_options" in body:
                status, message = self.reject_stream_options
                return httpx.Response(status, json={"error": {"message": message, "type": "x"}})
            want = bool(body.get("stream_options")) and self.honour_stream_options
            return httpx.Response(200, text=_sse(want, self.content),
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=_completion(usage=self.usage))


def _client(endpoint, base_url=GATEWAY):
    return openai.OpenAI(api_key=API_KEY, base_url=base_url, max_retries=0,
                         http_client=httpx.Client(transport=httpx.MockTransport(endpoint)))


def _async_client(endpoint, base_url=GATEWAY):
    return openai.AsyncOpenAI(api_key=API_KEY, base_url=base_url, max_retries=0,
                              http_client=httpx.AsyncClient(transport=httpx.MockTransport(endpoint)))


def _msgs():
    return [{"role": "user", "content": PROMPT}]


@pytest.fixture
def tracker():
    t = track_costs.init(local_mode=True, batch_size=100, flush_interval=0.2)
    yield t
    track_costs.shutdown()


def _events(tracker):
    tracker.flush()
    tracker._batcher._join_inflight(time.monotonic() + 5)
    return tracker.get_local_events()


def _one(tracker):
    events = _events(tracker)
    assert len(events) == 1, events
    return events[0]


# ── Idempotency ───────────────────────────────────────────────────────────

class TestEventId:
    def test_every_call_gets_a_unique_uuid(self, tracker):
        client = _client(Endpoint())
        for _ in range(5):
            client.chat.completions.create(model=REQUESTED, messages=_msgs())
        ids = [e["event_id"] for e in _events(tracker)]
        assert len(ids) == 5 and len(set(ids)) == 5
        assert all(UUID_HEX.match(i) for i in ids)

    def test_failed_and_streamed_calls_get_one_too(self, tracker):
        _client(Endpoint())  # warm import
        with pytest.raises(openai.AuthenticationError):
            _client(Endpoint(error=(401, "bad key"))).chat.completions.create(
                model=REQUESTED, messages=_msgs())
        for _ in _client(Endpoint()).chat.completions.create(
                model=REQUESTED, messages=_msgs(), stream=True):
            pass
        events = _events(tracker)
        assert len(events) == 2
        assert all(UUID_HEX.match(e["event_id"]) for e in events)

    def test_id_is_stable_across_delivery_retries(self, tracker):
        """Minted at creation: every resend of a failed batch carries the same ids."""
        attempts = []

        def flaky(events):
            attempts.append([e["event_id"] for e in events])
            return len(attempts) > 1  # first delivery fails, the retry succeeds

        tracker._batcher.shutdown()
        tracker._batcher = HybridBatcher(batch_size=100, flush_interval=60, flush_callback=flaky)
        client = _client(Endpoint())
        client.chat.completions.create(model=REQUESTED, messages=_msgs())
        client.chat.completions.create(model=REQUESTED, messages=_msgs())

        tracker._batcher.flush()
        tracker._batcher._join_inflight(time.monotonic() + 5)
        assert tracker._batcher.retry_failed_batches() == 1

        assert len(attempts) == 2
        assert attempts[0] == attempts[1]
        assert len(set(attempts[0])) == 2

    def test_caller_supplied_id_is_kept(self, tracker):
        tracker._record_event({"model": "m", "event_id": "mine-1"})
        assert _one(tracker)["event_id"] == "mine-1"

    def test_outcome_records_get_no_event_id(self, tracker):
        with track_costs.workflow("job-a"):
            track_costs.outcome(True)
        records = _events(tracker)
        assert [r.get("record_type") for r in records] == ["outcome"]
        assert "event_id" not in records[0]


# ── Response identity and gateway host ────────────────────────────────────

class TestResponseIdentity:
    def test_requested_model_is_priced_served_model_is_metadata(self, tracker):
        _client(Endpoint()).chat.completions.create(model=REQUESTED, messages=_msgs())
        event = _one(tracker)
        assert event["model"] == REQUESTED
        assert event["metadata"]["response_model"] == SERVED
        assert event["metadata"]["response_id"] == "chatcmpl-abc123"

    def test_stream_identity_comes_from_chunks(self, tracker):
        for _ in _client(Endpoint()).chat.completions.create(
                model=REQUESTED, messages=_msgs(), stream=True):
            pass
        meta = _one(tracker)["metadata"]
        assert meta["response_model"] == SERVED
        assert meta["response_id"] == "chatcmpl-s1"

    def test_responses_api_identity(self, tracker):
        _client(Endpoint()).responses.create(model=REQUESTED, input=PROMPT)
        event = _one(tracker)
        assert event["model"] == REQUESTED
        assert (event["input_tokens"], event["output_tokens"]) == (12, 3)
        meta = event["metadata"]
        assert meta["response_model"] == SERVED
        assert meta["response_id"] == "resp_789"
        assert meta["usage_source"] == "response"

    def test_responses_stream_identity_ignores_item_ids(self, tracker):
        for _ in _client(Endpoint()).responses.create(model=REQUESTED, input=PROMPT, stream=True):
            pass
        event = _one(tracker)
        assert (event["input_tokens"], event["output_tokens"]) == (12, 3)
        assert event["metadata"]["response_id"] == "resp_789"
        assert event["metadata"]["usage_source"] == "response"

    def test_gateway_host_is_recorded_without_path(self, tracker):
        base = "https://gateway.example/v1/deploy-secret-name"
        _client(Endpoint(), base_url=base).chat.completions.create(model=REQUESTED, messages=_msgs())
        meta = _one(tracker)["metadata"]
        assert meta["gateway_host"] == "gateway.example"
        assert "deploy-secret-name" not in json.dumps(meta)

    def test_openai_itself_is_not_a_gateway(self, tracker):
        _client(Endpoint(), base_url=OPENAI).chat.completions.create(model=REQUESTED, messages=_msgs())
        assert "gateway_host" not in _one(tracker)["metadata"]

    def test_failed_call_still_records_gateway(self, tracker):
        with pytest.raises(openai.InternalServerError):
            _client(Endpoint(error=(502, "upstream down"))).chat.completions.create(
                model=REQUESTED, messages=_msgs())
        event = _one(tracker)
        assert event["success"] is False
        assert event["metadata"]["gateway_host"] == "gateway.example"
        assert event["metadata"]["usage_source"] == "missing"
        assert "response_id" not in event["metadata"]


# ── usage_source ──────────────────────────────────────────────────────────

class TestUsageSource:
    def test_response_usage(self, tracker):
        _client(Endpoint()).chat.completions.create(model=REQUESTED, messages=_msgs())
        event = _one(tracker)
        assert (event["input_tokens"], event["output_tokens"], event["cached_tokens"]) == (12, 3, 4)
        assert event["metadata"]["usage_source"] == "response"

    def test_missing_usage_is_flagged_not_presented_as_zero_usage(self, tracker):
        _client(Endpoint(usage=False)).chat.completions.create(model=REQUESTED, messages=_msgs())
        event = _one(tracker)
        # The call happened and is kept; its zero counts are labelled placeholders.
        assert event["success"] is True
        assert (event["input_tokens"], event["output_tokens"]) == (0, 0)
        assert event["metadata"]["usage_source"] == "missing"

    def test_streamed_usage(self, tracker):
        for _ in _client(Endpoint()).chat.completions.create(
                model=REQUESTED, messages=_msgs(), stream=True):
            pass
        event = _one(tracker)
        assert (event["input_tokens"], event["output_tokens"]) == (12, 3)
        assert event["metadata"]["usage_source"] == "response"

    def test_stream_without_usage_is_estimated(self, tracker):
        """Gateway ignores stream_options: output is counted locally, input unknown."""
        for _ in _client(Endpoint(honour_stream_options=False)).chat.completions.create(
                model=REQUESTED, messages=_msgs(), stream=True):
            pass
        event = _one(tracker)
        assert event["input_tokens"] == 0
        assert event["output_tokens"] > 0
        assert event["metadata"]["usage_source"] == "estimated"

    def test_empty_stream_without_usage_is_missing(self, tracker):
        for _ in _client(Endpoint(honour_stream_options=False, content="")).chat.completions.create(
                model=REQUESTED, messages=_msgs(), stream=True):
            pass
        event = _one(tracker)
        assert (event["input_tokens"], event["output_tokens"]) == (0, 0)
        assert event["metadata"]["usage_source"] == "missing"

    def test_abandoned_stream_before_usage_is_not_reported_complete(self, tracker):
        stream = _client(Endpoint()).chat.completions.create(
            model=REQUESTED, messages=_msgs(), stream=True)
        for _ in stream:
            break  # caller stops after the first chunk; usage chunk never read
        stream.close()
        assert _one(tracker)["metadata"]["usage_source"] in ("estimated", "missing")


# ── Async ─────────────────────────────────────────────────────────────────

class TestAsync:
    def test_async_create(self, tracker):
        async def run():
            return await _async_client(Endpoint()).chat.completions.create(
                model=REQUESTED, messages=_msgs())
        asyncio.run(run())
        event = _one(tracker)
        assert UUID_HEX.match(event["event_id"])
        assert event["metadata"]["gateway_host"] == "gateway.example"
        assert event["metadata"]["usage_source"] == "response"
        assert event["metadata"]["response_model"] == SERVED

    def test_async_stream_with_rejected_stream_options(self, tracker):
        endpoint = Endpoint(reject_stream_options=(400, "Unsupported field: stream_options"))

        async def run():
            stream = await _async_client(endpoint).chat.completions.create(
                model=REQUESTED, messages=_msgs(), stream=True)
            async for _ in stream:
                pass
        asyncio.run(run())
        assert len(endpoint.requests) == 2
        meta = _one(tracker)["metadata"]
        assert meta["stream_options_rejected"] is True
        assert meta["usage_source"] == "estimated"


# ── stream_options fallback ───────────────────────────────────────────────

class TestStreamOptionsFallback:
    @pytest.mark.parametrize("status,message", [
        (400, "Unsupported field: stream_options"),                 # names the option
        (400, "Unrecognized request argument supplied: include_usage"),
        (400, "Request contains an unsupported field."),            # generic wording
        (422, "Unknown parameter in request body"),
        (400, "extra fields not permitted"),
    ])
    def test_rejection_is_retried_once_without_the_option(self, tracker, status, message):
        endpoint = Endpoint(reject_stream_options=(status, message))
        chunks = list(_client(endpoint).chat.completions.create(
            model=REQUESTED, messages=_msgs(), stream=True))
        assert chunks, "caller must still get the stream"
        assert len(endpoint.requests) == 2
        assert "stream_options" in endpoint.requests[0]
        assert "stream_options" not in endpoint.requests[1]
        event = _one(tracker)
        assert event["success"] is True
        assert event["metadata"]["stream_options_rejected"] is True

    @pytest.mark.parametrize("status,message,exc", [
        (429, "Rate limit reached; unsupported field burst", openai.RateLimitError),
        (401, "Invalid API key provided.", openai.AuthenticationError),
        (403, "insufficient_user_quota", openai.PermissionDeniedError),
        (500, "upstream error: unknown parameter", openai.InternalServerError),
        (400, "This model's maximum context length is 8192 tokens", openai.BadRequestError),
        (400, "Invalid value for parameter 'temperature'", openai.BadRequestError),
    ])
    def test_unrelated_errors_are_not_resent(self, tracker, status, message, exc):
        endpoint = Endpoint(error=(status, message))
        with pytest.raises(exc):
            _client(endpoint).chat.completions.create(
                model=REQUESTED, messages=_msgs(), stream=True)
        assert len(endpoint.requests) == 1
        event = _one(tracker)
        assert event["success"] is False
        assert "stream_options_rejected" not in event["metadata"]

    def test_caller_supplied_stream_options_are_never_stripped(self, tracker):
        endpoint = Endpoint(reject_stream_options=(400, "Unsupported field: stream_options"))
        with pytest.raises(openai.BadRequestError):
            _client(endpoint).chat.completions.create(
                model=REQUESTED, messages=_msgs(), stream=True,
                stream_options={"include_usage": True})
        assert len(endpoint.requests) == 1


# ── Attribution through a gateway ─────────────────────────────────────────

class TestAttribution:
    def test_agent_job_trace_tree(self, tracker):
        """Agent -> job (one workflow run = one trace) -> calls, no cross-talk."""
        client = _client(Endpoint())
        plan = {("research-agent", "job-a"): 2, ("research-agent", "job-b"): 2,
                ("planning-agent", "job-c"): 2}
        traces = {}
        for (agent, job), calls in plan.items():
            with track_costs.agent(agent), track_costs.workflow(job) as trace_id:
                traces[job] = trace_id
                for _ in range(calls):
                    client.chat.completions.create(model=REQUESTED, messages=_msgs())

        events = _events(tracker)
        assert len(events) == 6
        assert len({e["event_id"] for e in events}) == 6
        assert len(set(traces.values())) == 3
        for (agent, job), calls in plan.items():
            mine = [e for e in events if e["trace_id"] == traces[job]]
            assert len(mine) == calls
            assert {e["agent_name"] for e in mine} == {agent}
            assert {e["workflow"] for e in mine} == {job}
            assert sum(e["input_tokens"] for e in mine) == 12 * calls


# ── Compatibility and privacy ─────────────────────────────────────────────

class TestCompatibility:
    def test_caller_metadata_is_preserved_alongside(self, tracker):
        with track_costs.metadata(user_id="u-1", tenant="acme"):
            _client(Endpoint(), base_url=OPENAI).chat.completions.create(
                model=REQUESTED, messages=_msgs())
        meta = _one(tracker)["metadata"]
        assert meta["user_id"] == "u-1" and meta["tenant"] == "acme"
        assert meta["usage_source"] == "response"

    def test_observed_values_win_over_a_colliding_caller_key(self, tracker):
        with track_costs.metadata(usage_source="mine"):
            _client(Endpoint()).chat.completions.create(model=REQUESTED, messages=_msgs())
        assert _one(tracker)["metadata"]["usage_source"] == "response"

    def test_no_prompt_completion_or_key_leaves_the_process(self, tracker):
        _client(Endpoint()).chat.completions.create(model=REQUESTED, messages=_msgs())
        for _ in _client(Endpoint()).chat.completions.create(
                model=REQUESTED, messages=_msgs(), stream=True):
            pass
        wire = json.dumps(_events(tracker))
        for secret in (PROMPT, "Hello there", API_KEY):
            assert secret not in wire

    def test_event_matches_backend_schema(self, tracker):
        """Only fields the ingest schema declares appear at the top level."""
        allowed = {
            "agent_name", "model", "input_tokens", "output_tokens", "total_tokens",
            "cached_tokens", "cache_write_tokens", "streaming", "cost", "latency_ms",
            "timestamp", "success", "error", "metadata", "input_hash", "event_id",
            "trace_id", "span_id", "parent_span_id", "workflow", "step_name",
            "step_index", "depth", "tool_name",
        }
        with track_costs.workflow("job-a"), track_costs.step("s"):
            _client(Endpoint()).chat.completions.create(model=REQUESTED, messages=_msgs())
        event = _one(tracker)
        assert set(event) <= allowed, set(event) - allowed
        assert len(event["event_id"]) <= 64


# ── Raw responses (with_raw_response / with_streaming_response) ───────────

class TestRawResponses:
    """
    create() through with_raw_response or with_streaming_response returns the
    HTTP response unread; usage arrives only when the caller parses it. The
    OpenAI Agents SDK streams this way (Runner.run_streamed).
    """

    def test_raw_response_is_recorded_when_parsed(self, tracker):
        raw = _client(Endpoint()).chat.completions.with_raw_response.create(
            model=REQUESTED, messages=_msgs())
        assert _events(tracker) == []
        completion = raw.parse()
        assert completion.choices[0].message.content == "Hello there"
        assert raw.parse() is completion
        event = _one(tracker)
        assert (event["input_tokens"], event["output_tokens"]) == (12, 3)
        assert event["metadata"]["usage_source"] == "response"

    def test_raw_response_keeps_http_details(self, tracker):
        raw = _client(Endpoint()).chat.completions.with_raw_response.create(
            model=REQUESTED, messages=_msgs())
        assert raw.http_response.status_code == 200
        raw.parse()

    def test_streaming_response_stream_is_recorded(self, tracker):
        client = _client(Endpoint())
        with client.chat.completions.with_streaming_response.create(
                model=REQUESTED, messages=_msgs(), stream=True) as response:
            for _ in response.parse():
                pass
        event = _one(tracker)
        assert event["streaming"] is True
        assert (event["input_tokens"], event["output_tokens"]) == (12, 3)

    def test_async_responses_stream_as_the_agents_sdk_reads_it(self, tracker):
        async def run():
            client = _async_client(Endpoint())
            async with client.responses.with_streaming_response.create(
                    model=REQUESTED, input=PROMPT, stream=True) as response:
                stream = await response.parse()
                async for _ in stream:
                    pass
        asyncio.run(run())
        event = _one(tracker)
        assert event["streaming"] is True
        assert (event["input_tokens"], event["output_tokens"]) == (12, 3)
        assert event["metadata"]["response_id"] == "resp_789"

    def test_async_raw_response_is_recorded_when_parsed(self, tracker):
        async def run():
            raw = await _async_client(Endpoint()).responses.with_raw_response.create(
                model=REQUESTED, input=PROMPT)
            return raw.parse()
        asyncio.run(run())
        event = _one(tracker)
        assert (event["input_tokens"], event["output_tokens"]) == (12, 3)

    def test_failed_raw_call_is_still_recorded(self, tracker):
        with pytest.raises(openai.InternalServerError):
            _client(Endpoint(error=(502, "upstream down"))).chat.completions.with_raw_response.create(
                model=REQUESTED, messages=_msgs())
        assert _one(tracker)["success"] is False
