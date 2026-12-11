import httpx

from app.container import build_llm_router
from app.core.config import Settings
from app.core.schemas import RuntimeConfigData
from app.llm.router import LLMMessage, LLMRouter, ModelRoute, OpenAICompatibleProvider


class _FailingProvider:
    name = "failing"

    def generate(self, **kwargs):
        raise RuntimeError("429 Rate Limit Exceeded")

    def stream(self, **kwargs):
        raise RuntimeError("429 Rate Limit Exceeded")
        yield  # pragma: no cover


class _WorkingProvider:
    name = "backup"

    def __init__(self, reply: str = "Fallback answer [S1]."):
        self.reply = reply
        self.calls = 0

    def generate(self, **kwargs):
        self.calls += 1
        return self.reply, 12, 5

    def stream(self, **kwargs):
        self.calls += 1
        for tok in ["Fallback ", "answer ", "[S1]."]:
            yield tok, 12, 5
        yield "", 12, 5


def test_custom_router_complexity_and_fallback():
    failing = _FailingProvider()
    backup = _WorkingProvider()

    router = LLMRouter(
        fast_routes=[ModelRoute(failing, "gemini-3.1-flash-lite"), ModelRoute(backup, "backup-fast")],
        strong_routes=[ModelRoute(backup, "gemini-3-flash-preview")],
        cooldown_seconds=60.0,
    )

    assert router.classify_complexity("What is our PTO?") == "fast"
    assert router.classify_complexity("Compare and analyze our Q3 and Q4 retention metrics.") == "strong"

    res = router.generate(
        messages=[LLMMessage(role="user", content="What is our PTO?")],
        complexity="fast",
    )
    assert res.text == "Fallback answer [S1]."
    assert res.fallback_used is True
    assert res.model == "backup-fast"
    assert res.prompt_tokens == 12
    assert res.completion_tokens == 5

    # Streaming route also works cleanly via fallback
    events = list(
        router.stream(
            messages=[LLMMessage(role="user", content="Compare and analyze latency tradeoffs.")],
            complexity="auto",
        )
    )
    done = events[-1]
    assert done.done is True
    assert done.result is not None
    assert done.result.route_tier == "strong"
    assert done.result.text == "Fallback answer [S1]."


def test_groq_qwen3_fallback_wiring_and_stream_parsing(monkeypatch):
    settings = Settings(
        llm_provider="auto",
        gemini_api_key="gem-test-key",
        groq_api_key="groq-test-key",
        groq_fallback_model="qwen/qwen3.8-27b",
    )
    router = build_llm_router(settings, RuntimeConfigData())
    assert [f"{r.provider.name}:{r.model}" for r in router.fast_routes] == [
        "gemini:gemini-3.1-flash-lite",
        "groq:qwen/qwen3.8-27b",
    ]
    assert [f"{r.provider.name}:{r.model}" for r in router.strong_routes] == [
        "gemini:gemini-3.1-flash-lite",
        "groq:qwen/qwen3.8-27b",
    ]

    captured_payloads = []

    class _MockResp:
        def __init__(self, json_data=None, lines=None):
            self._json = json_data
            self._lines = lines or []

        def raise_for_status(self):
            return None

        def json(self):
            return self._json

        def iter_lines(self):
            return iter(self._lines)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _MockHttpxClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json, headers):
            captured_payloads.append(json)
            return _MockResp(
                json_data={
                    "choices": [{"message": {"content": "<think>internal</think>Employees get 22 days [S1]."}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 7},
                }
            )

        def stream(self, method, url, json, headers):
            captured_payloads.append(json)
            sse_lines = [
                'data: {"choices": [{"delta": {"content": null}}]}',
                'data: {"choices": [{"delta": {"content": "Employees get "}}]}',
                'data: {"choices": [{"delta": {"content": "22 days [S1]."}}]}',
                'data: {"choices": [], "usage": {"prompt_tokens": 21, "completion_tokens": 8}}',
                "data: [DONE]",
            ]
            return _MockResp(lines=sse_lines)

    monkeypatch.setattr(httpx, "Client", _MockHttpxClient)

    groq_provider = OpenAICompatibleProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key="groq-test-key",
        provider_name="groq",
    )
    failing_gemini = _FailingProvider()
    failing_gemini.name = "gemini"
    fallback_router = LLMRouter(
        fast_routes=[ModelRoute(failing_gemini, "gemini-3.1-flash-lite"), ModelRoute(groq_provider, "qwen/qwen3.8-27b")],
        strong_routes=[ModelRoute(failing_gemini, "gemini-3.1-flash-lite"), ModelRoute(groq_provider, "qwen/qwen3.8-27b")],
    )

    gen_res = fallback_router.generate(messages=[LLMMessage(role="user", content="Privilege leave?")])
    assert gen_res.provider == "groq"
    assert gen_res.model == "qwen/qwen3.8-27b"
    assert gen_res.fallback_used is True
    assert gen_res.text == "Employees get 22 days [S1]."
    assert captured_payloads[0]["reasoning_format"] == "hidden"

    stream_events = list(fallback_router.stream(messages=[LLMMessage(role="user", content="Privilege leave?")]))
    assert stream_events[-1].done is True
    assert stream_events[-1].result is not None
    assert stream_events[-1].result.provider == "groq"
    assert stream_events[-1].result.text == "Employees get 22 days [S1]."
    assert stream_events[-1].result.prompt_tokens == 21
    assert stream_events[-1].result.completion_tokens == 8
    assert captured_payloads[1]["stream_options"] == {"include_usage": True}
