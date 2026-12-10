"""
AgentCost OpenAI Interceptor

Monkey patches OpenAI SDK (v1.x+) to intercept all chat completion calls.
Uses exact token counts from API response — no estimation needed.

Supports:
- Synchronous create()
- Async create() via AsyncCompletions
- Streaming responses (sync and async)
"""

import re
import time
import hashlib
import inspect
from functools import wraps
from typing import Callable, Optional, Tuple
from datetime import datetime, timezone
from urllib.parse import urlsplit

from .cost_calculator import calculate_cost
from .config import get_config
from .capabilities import CAPABILITY_KEY, fingerprint
# Guard preventing double-counting when LangChain (or another higher-level
# interceptor) calls OpenAI under the hood. Shared by every interceptor — see
# _reentrancy.py for why it is a ContextVar and not a thread-local.
from ._reentrancy import in_tracking, enter_tracking, exit_tracking
from . import limits as _limits


def _hash_input(input_text: str) -> str:
    """Hash input text for caching pattern detection."""
    normalized = input_text.lower().strip()
    return hashlib.sha256(normalized.encode()).hexdigest()


def _extract_messages_text(messages) -> str:
    """Extract text content from OpenAI messages format."""
    parts = []
    if not messages:
        return ""
    for msg in messages:
        if isinstance(msg, dict):
            content = msg.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        parts.append(part.get("text", ""))
        elif hasattr(msg, "content"):
            parts.append(str(msg.content or ""))
    return " ".join(parts)


def _materialize_iterables(kwargs) -> None:
    """Replace one-shot iterables in the request with lists, in place.

    Both SDKs type these parameters as Iterable, so passing a generator is
    valid usage. Reading it to hash the prompt would consume it and the
    provider would then receive an empty conversation, so it must be
    materialized before either we or the SDK iterate it.
    """
    for key in ("messages", "input"):
        value = kwargs.get(key)
        if value is not None and not isinstance(value, (str, bytes, list, tuple, dict)):
            kwargs[key] = list(value)


def _extract_input_text(kwargs) -> str:
    """
    Extract prompt text from either API's request shape.

    chat.completions uses `messages`; the Responses API uses `input`, which may
    be a bare string or the same message-list structure. Materializes kwargs in
    place first — see _materialize_iterables.
    """
    _materialize_iterables(kwargs)
    if "messages" in kwargs:
        return _extract_messages_text(kwargs.get("messages"))
    value = kwargs.get("input")
    if isinstance(value, str):
        return value
    return _extract_messages_text(value)


def _usage_tokens(usage) -> tuple:
    """
    Read (input, output) tokens from either usage shape.

    chat.completions reports prompt_tokens/completion_tokens; the Responses API
    reports input_tokens/output_tokens.
    """
    if not usage:
        return 0, 0
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    if prompt is not None or completion is not None:
        return prompt or 0, completion or 0
    return (
        getattr(usage, "input_tokens", 0) or 0,
        getattr(usage, "output_tokens", 0) or 0,
    )


def _cached_input_tokens(usage) -> int:
    """Cached prompt tokens; billed at a discount `cost` does not apply."""
    if not usage:
        return 0
    details = getattr(usage, "prompt_tokens_details", None) or getattr(
        usage, "input_tokens_details", None
    )
    if details is None:
        return 0
    return getattr(details, "cached_tokens", 0) or 0


# ── Call metadata ────────────────────────────────────────────────
#
# Keys the interceptor writes into event metadata. They describe the call as
# observed, never its content, and are written after caller metadata so a
# caller key of the same name cannot misreport where a figure came from.
#
#   response_model  model id the endpoint reported serving (may differ from
#                   the requested `model`, which stays the priced field)
#   response_id     the endpoint's id for the call, for reconciling a row
#                   against a gateway or provider console
#   gateway_host    host of a non-OpenAI base_url (gateway, proxy, Azure...)
#   usage_source    where input/output token counts came from:
#                     "response"  - the endpoint's usage object
#                     "estimated" - streamed call whose output_tokens was
#                                   counted locally from the streamed text
#                                   because usage reported none; input_tokens
#                                   is the endpoint's figure if usage arrived
#                                   at all, otherwise unknown (recorded as 0)
#                     "missing"   - no usage and nothing to count from; both
#                                   token counts are 0 placeholders, not zero
#                                   usage
#   stream_options_rejected  True when the endpoint refused the injected
#                   stream_options and the call was resent without it

USAGE_FROM_RESPONSE = "response"
USAGE_ESTIMATED = "estimated"
USAGE_MISSING = "missing"

# Hosts that are OpenAI itself; any other base_url is recorded as a gateway.
_OPENAI_HOSTS = frozenset({"api.openai.com"})

# Bounded so a misbehaving endpoint cannot bloat every event.
_MAX_ID_LEN = 255


def _gateway_host(resource) -> Optional[str]:
    """Host of the client's base_url when it is not OpenAI's own API.

    Host only: a base_url path can carry deployment names or tokens.
    """
    try:
        base_url = getattr(getattr(resource, "_client", None), "base_url", None)
        if base_url is None:
            return None
        host = getattr(base_url, "host", None) or urlsplit(str(base_url)).hostname
    except Exception:
        return None
    if not host:
        return None
    host = str(host).lower()
    return None if host in _OPENAI_HOSTS else host[:_MAX_ID_LEN]


def _short(value) -> Optional[str]:
    return value[:_MAX_ID_LEN] if isinstance(value, str) and value else None


def _response_identity(obj) -> Tuple[Optional[str], Optional[str]]:
    """(model, id) as the endpoint reported them, or None for each."""
    if obj is None:
        return None, None
    return _short(getattr(obj, "model", None)), _short(getattr(obj, "id", None))


# Generic wording for "you sent a field I do not accept". Only consulted for
# a 400/422, and only when we injected stream_options ourselves.
_PARAM_REJECTION = re.compile(
    # Not "invalid": that word describes a bad *value* ("invalid value for
    # parameter temperature"), which dropping stream_options cannot fix.
    r"\b(unsupported|unrecogni[sz]ed|unknown|unexpected|extra|"
    r"not (?:allowed|permitted|supported))\b[^.\n]{0,40}?"
    r"\b(fields?|param(?:eter)?s?|arguments?|keys?|propert(?:y|ies))\b",
    re.IGNORECASE,
)


def _rejects_stream_options(exc: Exception) -> bool:
    """True when an error is the endpoint refusing our injected stream_options.

    An error that names the option is accepted whatever its type -- that was
    the original rule, and also covers an old openai package raising TypeError
    for an unknown keyword. Generic "unsupported field" wording is accepted
    only on a 400/422, so rate limits, auth failures and server errors are
    never resent.
    """
    param = getattr(exc, "param", None)
    if isinstance(param, str) and "stream_options" in param:
        return True
    message = str(exc)
    if "stream_options" in message or "include_usage" in message:
        return True
    if getattr(exc, "status_code", None) not in (400, 422):
        return False
    return bool(_PARAM_REJECTION.search(message))


def _call_metadata(
    gateway_host: Optional[str],
    usage_source: str,
    response_model: Optional[str] = None,
    response_id: Optional[str] = None,
    stream_options_rejected: bool = False,
) -> dict:
    meta = {"usage_source": usage_source}
    if response_model:
        meta["response_model"] = response_model
    if response_id:
        meta["response_id"] = response_id
    if gateway_host:
        meta["gateway_host"] = gateway_host
    if stream_options_rejected:
        meta["stream_options_rejected"] = True
    return meta


def _get_effective_agent_name(config, explicit: Optional[str] = None) -> str:
    """Get the effective agent name, respecting context variable override."""
    if explicit:
        return explicit
    from .tracker import _agent_name_var
    ctx_name = _agent_name_var.get(None)
    if ctx_name:
        return ctx_name
    if config:
        return config.default_agent_name
    return "default"


class OpenAIInterceptor:
    """
    Intercepts OpenAI SDK (v1.x+) chat completion calls by monkey patching.

    Usage:
        interceptor = OpenAIInterceptor(event_callback=my_callback)
        interceptor.start()
        # ... user's OpenAI code runs normally ...
        interceptor.stop()
    """

    def __init__(self, event_callback: Callable[[dict], None]):
        self.event_callback = event_callback
        self.is_active = False
        # (owner_class, attribute, original_callable) for every patched surface.
        self._patches = []

    def start(self) -> bool:
        """
        Begin intercepting OpenAI SDK calls.

        Returns:
            True if successfully started, False if OpenAI SDK is not installed.
        """
        if self.is_active:
            return True

        try:
            from openai.resources.chat.completions import Completions

            # parse() (structured outputs) posts directly instead of going
            # through create(), and the Responses API is a separate resource.
            self._patch(Completions, "create", is_async=False)
            self._patch(Completions, "parse", is_async=False)

            try:
                from openai.resources.chat.completions import AsyncCompletions
                self._patch(AsyncCompletions, "create", is_async=True)
                self._patch(AsyncCompletions, "parse", is_async=True)
            except ImportError:
                pass

            try:
                from openai.resources.responses import Responses, AsyncResponses
                self._patch(Responses, "create", is_async=False)
                self._patch(AsyncResponses, "create", is_async=True)
            except ImportError:
                pass

            self.is_active = True

            config = get_config()
            if config and config.debug:
                print("[AgentCost] OpenAI interceptor started")

            return True

        except ImportError:
            return False
        except Exception as e:
            # Never leave the SDK half-patched: stop() bails on an interceptor
            # that never became active, so undo the surfaces ourselves.
            self._unpatch()
            config = get_config()
            if config and config.debug:
                print(f"[AgentCost] Failed to start OpenAI interceptor: {e}")
            return False

    def _unpatch(self) -> None:
        """Undo every surface patched by _patch."""
        for owner, attr, original in self._patches:
            setattr(owner, attr, original)
        self._patches = []

    def stop(self) -> None:
        """Stop intercepting, restore original methods."""
        if not self.is_active:
            return

        self._unpatch()

        self.is_active = False

        config = get_config()
        if config and config.debug:
            print("[AgentCost] OpenAI interceptor stopped")

    def _build_event(
        self,
        model: str,
        agent_name: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        input_hash: str,
        error_message: Optional[str] = None,
        streaming: bool = False,
        cached_tokens: int = 0,
        capabilities: Optional[dict] = None,
        call_metadata: Optional[dict] = None,
    ) -> dict:
        """Build a standardized event dict."""
        cost = calculate_cost(
            model, input_tokens, output_tokens, cached_tokens=cached_tokens
        )
        event = {
            "agent_name": agent_name,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost": cost,
            "latency_ms": latency_ms,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "success": error_message is None,
            "error": error_message,
            "input_hash": input_hash,
        }
        if streaming:
            event["streaming"] = True
        if cached_tokens:
            event["cached_tokens"] = cached_tokens

        try:
            from .tracker import get_effective_metadata
            meta = get_effective_metadata()
            if meta:
                event["metadata"] = meta
        except ImportError:
            pass

        if call_metadata:
            # After caller metadata: these record what was observed on the
            # wire, so a caller key of the same name must not overwrite them.
            event["metadata"] = {**event.get("metadata", {}), **call_metadata}

        if capabilities:
            # Reserved namespace, merged after user metadata so a caller's own
            # keys can never collide with the capability fingerprint.
            event.setdefault("metadata", {})
            event["metadata"][CAPABILITY_KEY] = capabilities

        return event

    def _emit(self, event: dict) -> None:
        """Emit event to callback, swallowing any callback errors."""
        try:
            self.event_callback(event)
        except Exception:
            self._on_tracking_error()

    def _record_call(
        self,
        response,
        model: str,
        agent_name: str,
        input_hash: str,
        start_time: float,
        error_message: Optional[str] = None,
        capabilities: Optional[dict] = None,
        gateway_host: Optional[str] = None,
        stream_options_rejected: bool = False,
    ) -> None:
        """Build and emit the event for a finished non-streaming call.

        Every step runs under one guard because callers invoke this from a
        ``finally`` block: an exception here would replace the caller's
        response and skip the exit_tracking() that follows it.
        """
        try:
            usage = getattr(response, "usage", None)
            input_tokens, output_tokens = _usage_tokens(usage)
            response_model, response_id = _response_identity(response)
            self._emit(self._build_event(
                model, agent_name, input_tokens, output_tokens,
                int((time.time() - start_time) * 1000),
                input_hash, error_message,
                cached_tokens=_cached_input_tokens(usage),
                capabilities=capabilities,
                call_metadata=_call_metadata(
                    gateway_host,
                    USAGE_FROM_RESPONSE if usage else USAGE_MISSING,
                    response_model, response_id,
                    stream_options_rejected,
                ),
            ))
        except Exception:
            self._on_tracking_error()

    @staticmethod
    def _on_tracking_error() -> None:
        """Report a tracking failure without disturbing the caller."""
        config = get_config()
        if config and config.debug:
            import traceback
            traceback.print_exc()

    # ── Call surfaces ────────────────────────────────────────────

    def _patch(self, owner, attr: str, is_async: bool):
        """Patch one call surface, remembering how to restore it."""
        original = getattr(owner, attr, None)
        if original is None:
            return None
        wrapper = (
            self._make_async_tracked(original) if is_async
            else self._make_sync_tracked(original)
        )
        setattr(owner, attr, wrapper)
        self._patches.append((owner, attr, original))
        return original

    @staticmethod
    def _prepare_stream_usage(kwargs) -> bool:
        """
        Ask chat.completions for usage on streamed responses, which it omits
        otherwise. True when we injected it, so the extra chunk can be hidden.
        """
        if not kwargs.get("stream", False):
            return False
        # Test the value, not just the key. client.chat.completions.stream()
        # forwards stream_options unconditionally, defaulted to openai's `omit`
        # /NOT_GIVEN sentinel, so a membership check reads as "the caller set
        # this" on every .stream() call and we never ask for usage -- those
        # calls then report zero tokens. Anything that is not a real mapping
        # means the caller did not actually supply options.
        existing = kwargs.get("stream_options")
        if isinstance(existing, dict):
            return False
        # chat.completions only — identified by its `messages` argument. The
        # Responses API takes `input` and already reports usage on its terminal
        # event, so sending stream_options there is at best redundant.
        if "messages" not in kwargs:
            return False
        kwargs["stream_options"] = {"include_usage": True}
        return True

    # ── Sync create ──────────────────────────────────────────────

    def _make_sync_tracked(self, original: Callable) -> Callable:
        """Build the tracked wrapper shared by create(), parse() and responses."""
        interceptor = self

        @wraps(original)
        def tracked(client_self, *args, **kwargs):
            config = get_config()
            if config and not config.enabled:
                return original(client_self, *args, **kwargs)

            # Skip if we're already inside a higher-level interceptor
            if in_tracking():
                return original(client_self, *args, **kwargs)
            token = enter_tracking()

            model = kwargs.get("model", args[0] if args else "unknown")
            is_stream = kwargs.get("stream", False)
            raw_mode = _is_raw_response(kwargs)
            agent_name = _get_effective_agent_name(config)
            model = _limits.gate(agent_name, model, kwargs, _extract_input_text(kwargs), token)
            input_hash = _hash_input(_extract_input_text(kwargs))
            caps = fingerprint(kwargs)
            gateway = _gateway_host(client_self)
            injected_usage = interceptor._prepare_stream_usage(kwargs)
            options_rejected = False

            start_time = time.time()
            error_message = None
            response = None

            try:
                try:
                    response = original(client_self, *args, **kwargs)
                except Exception as e:
                    # Some OpenAI-compatible gateways reject stream_options
                    # outright — retry as the caller originally wrote it rather
                    # than breaking their app.
                    if injected_usage and _rejects_stream_options(e):
                        kwargs.pop("stream_options", None)
                        injected_usage = False
                        options_rejected = True
                        response = original(client_self, *args, **kwargs)
                    else:
                        raise

                if raw_mode:
                    # Usage is in the body the caller has not parsed yet:
                    # track whatever parse() returns instead.
                    def on_parsed(parsed):
                        if is_stream:
                            return _SyncStreamWrapper(
                                parsed, model, agent_name, input_hash, start_time,
                                interceptor, hide_usage_chunk=injected_usage,
                                capabilities=caps, gateway_host=gateway,
                                stream_options_rejected=options_rejected,
                            )
                        interceptor._record_call(
                            parsed, model, agent_name, input_hash, start_time, None,
                            capabilities=caps, gateway_host=gateway,
                            stream_options_rejected=options_rejected,
                        )
                        return parsed

                    return _RawResponseProxy(response, on_parsed)

                if is_stream:
                    return _SyncStreamWrapper(
                        response, model, agent_name, input_hash, start_time,
                        interceptor, hide_usage_chunk=injected_usage,
                        capabilities=caps, gateway_host=gateway,
                        stream_options_rejected=options_rejected,
                    )

                return response

            except Exception as e:
                error_message = str(e)
                raise

            finally:
                # A streaming call that raised never produced a stream to wrap,
                # so its error is only recorded here. A raw response is
                # recorded when the caller parses it.
                if (not is_stream and not raw_mode) or error_message is not None:
                    interceptor._record_call(
                        response, model, agent_name, input_hash,
                        start_time, error_message, capabilities=caps,
                        gateway_host=gateway,
                        stream_options_rejected=options_rejected,
                    )
                exit_tracking(token)

        return tracked

    # ── Async create ─────────────────────────────────────────────

    def _make_async_tracked(self, original: Callable) -> Callable:
        """Async twin of _make_sync_tracked."""
        interceptor = self

        @wraps(original)
        async def tracked(client_self, *args, **kwargs):
            config = get_config()
            if config and not config.enabled:
                return await original(client_self, *args, **kwargs)

            # Skip if we're already inside a higher-level interceptor
            if in_tracking():
                return await original(client_self, *args, **kwargs)
            token = enter_tracking()

            model = kwargs.get("model", args[0] if args else "unknown")
            is_stream = kwargs.get("stream", False)
            raw_mode = _is_raw_response(kwargs)
            agent_name = _get_effective_agent_name(config)
            model = _limits.gate(agent_name, model, kwargs, _extract_input_text(kwargs), token)
            input_hash = _hash_input(_extract_input_text(kwargs))
            caps = fingerprint(kwargs)
            gateway = _gateway_host(client_self)
            injected_usage = interceptor._prepare_stream_usage(kwargs)
            options_rejected = False

            start_time = time.time()
            error_message = None
            response = None

            try:
                try:
                    response = await original(client_self, *args, **kwargs)
                except Exception as e:
                    # See the sync twin: retry without the injected option.
                    if injected_usage and _rejects_stream_options(e):
                        kwargs.pop("stream_options", None)
                        injected_usage = False
                        options_rejected = True
                        response = await original(client_self, *args, **kwargs)
                    else:
                        raise

                if raw_mode:
                    # See the sync twin.
                    def on_parsed(parsed):
                        if is_stream:
                            return _AsyncStreamWrapper(
                                parsed, model, agent_name, input_hash, start_time,
                                interceptor, hide_usage_chunk=injected_usage,
                                capabilities=caps, gateway_host=gateway,
                                stream_options_rejected=options_rejected,
                            )
                        interceptor._record_call(
                            parsed, model, agent_name, input_hash, start_time, None,
                            capabilities=caps, gateway_host=gateway,
                            stream_options_rejected=options_rejected,
                        )
                        return parsed

                    return _RawResponseProxy(response, on_parsed)

                if is_stream:
                    return _AsyncStreamWrapper(
                        response, model, agent_name, input_hash, start_time,
                        interceptor, hide_usage_chunk=injected_usage,
                        capabilities=caps, gateway_host=gateway,
                        stream_options_rejected=options_rejected,
                    )

                return response

            except Exception as e:
                error_message = str(e)
                raise

            finally:
                # See the sync wrapper: a failed stream is recorded here, a
                # raw response when it is parsed.
                if (not is_stream and not raw_mode) or error_message is not None:
                    interceptor._record_call(
                        response, model, agent_name, input_hash,
                        start_time, error_message, capabilities=caps,
                        gateway_host=gateway,
                        stream_options_rejected=options_rejected,
                    )
                exit_tracking(token)

        return tracked


# ── Raw responses ────────────────────────────────────────────────

# Set by the OpenAI SDK's with_raw_response / with_streaming_response wrappers.
# create() then returns the HTTP response unread, and the caller calls parse()
# to get the completion or the event stream. The OpenAI Agents SDK streams this
# way, so without this every streamed agent run was recorded with no usage.
_RAW_RESPONSE_HEADER = "x-stainless-raw-response"


def _is_raw_response(kwargs) -> bool:
    headers = kwargs.get("extra_headers")
    try:
        return any(str(key).lower() == _RAW_RESPONSE_HEADER for key in headers)
    except TypeError:
        return False


class _RawResponseProxy:
    """
    Stands in for an unread APIResponse and tracks what parse() returns.

    parse() is synchronous on APIResponse and LegacyAPIResponse and a coroutine
    on AsyncAPIResponse; both are handled. The tracked result is cached, so a
    second parse() returns the same object rather than recording twice, as the
    OpenAI SDK itself caches it. A caller that never parses (reading .text or
    .json() directly) is not recorded: the usage is never seen.
    """

    _UNSET = object()

    def __init__(self, response, on_parsed):
        self._response = response
        self._on_parsed = on_parsed
        self._parsed = _RawResponseProxy._UNSET

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_response"), name)

    def parse(self, *args, **kwargs):
        if self._parsed is not _RawResponseProxy._UNSET:
            cached = self._parsed
            if inspect.iscoroutinefunction(getattr(self._response, "parse", None)):
                async def again():
                    return cached
                return again()
            return cached

        result = self._response.parse(*args, **kwargs)
        if inspect.isawaitable(result):
            async def finish():
                self._parsed = self._on_parsed(await result)
                return self._parsed
            return finish()
        self._parsed = self._on_parsed(result)
        return self._parsed


# ── Stream wrappers ──────────────────────────────────────────────


class _StreamUsageMixin:
    """Bookkeeping shared by the sync and async Stream wrappers."""

    def __init__(self, stream, model, agent_name, input_hash, start_time,
                 interceptor, hide_usage_chunk=False, capabilities=None,
                 gateway_host=None, stream_options_rejected=False):
        self._stream = stream
        self._model = model
        self._agent_name = agent_name
        self._input_hash = input_hash
        self._start_time = start_time
        self._interceptor = interceptor
        self._capabilities = capabilities
        self._gateway_host = gateway_host
        self._stream_options_rejected = stream_options_rejected
        self._output_tokens = 0
        self._input_tokens = 0
        self._cached_tokens = 0
        self._accumulated_content = ""
        self._emitted = False
        self._hide_usage_chunk = hide_usage_chunk
        self._usage_seen = False
        self._response_model = None
        self._response_id = None

    def __getattr__(self, name):
        # object.__getattribute__ so a missing _stream raises instead of
        # recursing forever.
        return getattr(object.__getattribute__(self, "_stream"), name)

    def _suppress(self, chunk) -> bool:
        """
        Hide the trailing usage-only chunk when WE asked for it.

        stream_options adds a final chunk with empty `choices`, which would
        crash caller code doing `chunk.choices[0]`. Callers who requested usage
        themselves still receive it.
        """
        if not self._hide_usage_chunk:
            return False
        return not getattr(chunk, "choices", None) and bool(getattr(chunk, "usage", None))

    def _note_identity(self, obj) -> None:
        """Keep the first model/id the stream reports."""
        response_model, response_id = _response_identity(obj)
        self._response_model = self._response_model or response_model
        self._response_id = self._response_id or response_id

    def _process_chunk(self, chunk):
        # Chat chunks carry model/id directly. Responses API events (typed
        # "response.*") carry them only on a nested response object; their own
        # fields are never read, so no other id can be mistaken for the call's.
        event_type = getattr(chunk, "type", None)
        if isinstance(event_type, str) and event_type.startswith("response."):
            nested = getattr(chunk, "response", None)
            if nested is not None:
                self._note_identity(nested)
        else:
            self._note_identity(chunk)
        if hasattr(chunk, "choices") and chunk.choices:
            delta = chunk.choices[0].delta
            if hasattr(delta, "content") and delta.content:
                self._accumulated_content += delta.content
        # Responses API streams events rather than chat chunks; the terminal
        # one carries the completed response and its usage.
        if getattr(chunk, "type", None) in ("response.completed", "response.incomplete"):
            self._record_usage(getattr(getattr(chunk, "response", None), "usage", None))
        elif getattr(chunk, "usage", None):
            self._record_usage(chunk.usage)

    def _record_usage(self, usage):
        if not usage:
            return
        self._usage_seen = True
        input_tokens, output_tokens = _usage_tokens(usage)
        if input_tokens:
            self._input_tokens = input_tokens
        if output_tokens:
            self._output_tokens = output_tokens
        self._cached_tokens = _cached_input_tokens(usage) or self._cached_tokens

    def _emit_event(self, error_message=None):
        if self._emitted:
            return
        self._emitted = True

        latency_ms = int((time.time() - self._start_time) * 1000)

        # If no usage info from stream, estimate output tokens
        usage_source = USAGE_FROM_RESPONSE if self._usage_seen else USAGE_MISSING
        if self._output_tokens == 0 and self._accumulated_content:
            from .token_counter import TokenCounter
            self._output_tokens = TokenCounter.count_tokens(
                self._accumulated_content, self._model
            )
            usage_source = USAGE_ESTIMATED

        event = self._interceptor._build_event(
            self._model, self._agent_name,
            self._input_tokens, self._output_tokens,
            latency_ms, self._input_hash, error_message,
            streaming=True, cached_tokens=self._cached_tokens,
            capabilities=self._capabilities,
            call_metadata=_call_metadata(
                self._gateway_host, usage_source,
                self._response_model, self._response_id,
                self._stream_options_rejected,
            ),
        )
        self._interceptor._emit(event)


class _SyncStreamWrapper(_StreamUsageMixin):
    """Wraps an OpenAI sync Stream to capture metrics after full consumption."""

    def __iter__(self):
        # finally, not else: an early break (user hit stop, client
        # disconnected) throws GeneratorExit, a BaseException an `else` clause
        # never sees — and the call was billed regardless.
        try:
            for chunk in self._stream:
                self._process_chunk(chunk)
                if self._suppress(chunk):
                    continue
                yield chunk
        except Exception as e:
            self._emit_event(error_message=str(e))
            raise
        finally:
            self._emit_event()

    def __enter__(self):
        if hasattr(self._stream, "__enter__"):
            self._stream.__enter__()
        return self

    def __exit__(self, *args):
        if hasattr(self._stream, "__exit__"):
            self._stream.__exit__(*args)
        self._emit_event()

    def close(self):
        try:
            if hasattr(self._stream, "close"):
                return self._stream.close()
        finally:
            self._emit_event()


class _AsyncStreamWrapper(_StreamUsageMixin):
    """Wraps an OpenAI async Stream to capture metrics after full consumption."""

    async def __aiter__(self):
        # See the sync wrapper: `else` misses GeneratorExit, so an abandoned
        # stream is never recorded.
        try:
            async for chunk in self._stream:
                self._process_chunk(chunk)
                if self._suppress(chunk):
                    continue
                yield chunk
        except Exception as e:
            self._emit_event(error_message=str(e))
            raise
        finally:
            self._emit_event()

    async def __aenter__(self):
        if hasattr(self._stream, "__aenter__"):
            await self._stream.__aenter__()
        return self

    async def __aexit__(self, *args):
        if hasattr(self._stream, "__aexit__"):
            await self._stream.__aexit__(*args)
        self._emit_event()

    async def close(self):
        try:
            if hasattr(self._stream, "close"):
                return await self._stream.close()
        finally:
            self._emit_event()
