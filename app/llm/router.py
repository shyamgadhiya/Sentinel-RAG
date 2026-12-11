from dataclasses import dataclass, field
import json
import re
import time
from typing import Iterator, Literal, Protocol

import httpx

from app.core.telemetry import traced_span


_COMPLEX_KEYWORDS = re.compile(
    r"\b(compare|contrast|difference|differences|analyze|analyse|summarize|summarise|tradeoff|trade-offs|architecture|multi-step)\b",
    re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)

# Approximate USD per 1M tokens for observability cost tracking (free tier shows same usage tokens).
_MODEL_PRICE_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite-preview": (0.10, 0.40),
    "gemini-3-flash-preview": (0.30, 1.20),
    "gemini-3.1-pro-preview": (1.25, 5.00),
    "qwen/qwen3.8-27b": (0.20, 0.60),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = _MODEL_PRICE_PER_1M.get(model, (0.20, 0.80))
    return round((prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000, 8)


@dataclass(slots=True)
class LLMMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(slots=True)
class LLMResult:
    text: str
    model: str
    provider: str
    route_tier: Literal["fast", "strong"]
    fallback_used: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0


@dataclass(slots=True)
class LLMStreamEvent:
    delta_text: str = ""
    done: bool = False
    result: LLMResult | None = None


class LLMProvider(Protocol):
    name: str

    def generate(
        self,
        *,
        model: str,
        messages: list[LLMMessage],
        system_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int]: ...

    def stream(
        self,
        *,
        model: str,
        messages: list[LLMMessage],
        system_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[tuple[str, int, int]]: ...


class GeminiProvider:
    """Direct Google GenAI SDK adapter (Gemini 3.1 Flash Lite / Gemini 3 Flash / Gemini 3.1 Pro)."""

    name = "gemini"

    def __init__(self, api_key: str, timeout_seconds: float = 45.0):
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
            )
        return self._client

    @staticmethod
    def _format_contents(messages: list[LLMMessage]) -> list[dict]:
        formatted: list[dict] = []
        for msg in messages:
            role = "model" if msg.role == "assistant" else "user"
            formatted.append({"role": role, "parts": [{"text": msg.content}]})
        return formatted

    def generate(
        self,
        *,
        model: str,
        messages: list[LLMMessage],
        system_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        from google.genai import types

        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_prompt or None,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        resp = client.models.generate_content(
            model=model,
            contents=self._format_contents(messages),
            config=config,
        )
        text = (resp.text or "").strip()
        if not text:
            raise RuntimeError(f"Empty response from Gemini model '{model}'")
        usage = getattr(resp, "usage_metadata", None)
        p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        return text, p_tok, c_tok

    def stream(
        self,
        *,
        model: str,
        messages: list[LLMMessage],
        system_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[tuple[str, int, int]]:
        from google.genai import types

        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_prompt or None,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        p_tok = 0
        c_tok = 0
        for chunk in client.models.generate_content_stream(
            model=model,
            contents=self._format_contents(messages),
            config=config,
        ):
            usage = getattr(chunk, "usage_metadata", None)
            if usage:
                p_tok = int(getattr(usage, "prompt_token_count", p_tok) or p_tok)
                c_tok = int(getattr(usage, "candidates_token_count", c_tok) or c_tok)
            delta = getattr(chunk, "text", None) or ""
            if delta:
                yield delta, p_tok, c_tok
        yield "", p_tok, c_tok


class OpenAICompatibleProvider:
    """Lightweight HTTP adapter for OpenAI-compatible endpoints (Groq Qwen3, Ollama, OpenRouter)."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        timeout_seconds: float = 45.0,
        provider_name: str = "openai_compat",
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.name = provider_name

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _build_messages(messages: list[LLMMessage], system_prompt: str) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        if system_prompt:
            out.append({"role": "system", "content": system_prompt})
        out.extend({"role": m.role, "content": m.content} for m in messages)
        return out

    def _build_payload(
        self,
        *,
        model: str,
        messages: list[LLMMessage],
        system_prompt: str,
        temperature: float,
        max_tokens: int,
        stream: bool,
    ) -> dict:
        payload: dict = {
            "model": model,
            "messages": self._build_messages(messages, system_prompt),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if (self.name == "groq" or "api.groq.com" in self.base_url) and "qwen3" in model.lower():
            # Hide chain-of-thought blocks on Groq Qwen3 models so answers stay grounded & clean.
            payload["reasoning_format"] = "hidden"
        return payload

    def generate(
        self,
        *,
        model: str,
        messages: list[LLMMessage],
        system_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        payload = self._build_payload(
            model=model,
            messages=messages,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/chat/completions", json=payload, headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
        raw_text = (data["choices"][0]["message"].get("content") or "").strip()
        text = _THINK_BLOCK_RE.sub("", raw_text).strip()
        if not text:
            raise RuntimeError(f"Empty response from {self.name}/{model}")
        usage = data.get("usage") or {}
        return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    def stream(
        self,
        *,
        model: str,
        messages: list[LLMMessage],
        system_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[tuple[str, int, int]]:
        payload = self._build_payload(
            model=model,
            messages=messages,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        p_tok = 0
        c_tok = 0
        in_think = False
        pending = ""
        with httpx.Client(timeout=self.timeout_seconds) as client:
            with client.stream(
                "POST", f"{self.base_url}/chat/completions", json=payload, headers=self._headers()
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    chunk = json.loads(raw)
                    usage = chunk.get("usage")
                    if usage:
                        p_tok = int(usage.get("prompt_tokens", p_tok))
                        c_tok = int(usage.get("completion_tokens", c_tok))
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = (choices[0].get("delta") or {}).get("content") or ""
                    if not delta:
                        continue
                    pending += delta
                    if not in_think and "<think>" in pending.lower():
                        in_think = True
                        pending = _THINK_BLOCK_RE.sub("", pending)
                        if "<think>" in pending.lower():
                            pending = pending[: pending.lower().index("<think>")]
                    if in_think:
                        end_idx = pending.lower().find("</think>")
                        if end_idx == -1:
                            continue
                        pending = pending[end_idx + 8 :].lstrip()
                        in_think = False
                    if pending:
                        yield pending, p_tok, c_tok
                        pending = ""
        if pending and not in_think:
            yield pending, p_tok, c_tok
        yield "", p_tok, c_tok


class MockLLMProvider:
    """Deterministic local LLM provider for offline tests and eval runs without API keys."""

    name = "mock"

    def generate(
        self,
        *,
        model: str,
        messages: list[LLMMessage],
        system_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        last = messages[-1].content if messages else ""
        if "Rewrite the follow-up question" in system_prompt:
            # Return standalone query cleanly by stripping conversational lead-in.
            lines = [ln.strip() for ln in last.splitlines() if ln.strip()]
            q_line = next((ln.replace("Latest question:", "").strip() for ln in lines if ln.startswith("Latest question:")), last)
            return q_line, max(1, len(last.split())), max(1, len(q_line.split()))

        source_matches = re.findall(
            r"\[S(\d+)\]\s*\(([^)]+)\):\s*(.*?)(?=\n\n\[S\d+\]\s*\(|\Z)",
            last,
            flags=re.DOTALL,
        )
        if not source_matches:
            answer = "I could not find this information in the provided sources."
        else:
            top_id, _meta, snippet = source_matches[0]
            lines = [ln.strip() for ln in snippet.strip().splitlines() if ln.strip()]
            # Skip optional [Section Heading] prefix line when synthesizing mock snippet.
            body_lines = [ln for ln in lines if not (ln.startswith("[") and ln.endswith("]"))]
            body = " ".join(body_lines or lines)[:280]
            answer = f"Based on the available documents, {body} [S{top_id}]."

        p_tok = sum(len(m.content.split()) for m in messages) + len(system_prompt.split())
        c_tok = len(answer.split())
        return answer, p_tok, c_tok

    def stream(
        self,
        *,
        model: str,
        messages: list[LLMMessage],
        system_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[tuple[str, int, int]]:
        text, p_tok, c_tok = self.generate(
            model=model,
            messages=messages,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        words = text.split(" ")
        for idx, word in enumerate(words):
            suffix = " " if idx < len(words) - 1 else ""
            yield word + suffix, p_tok, c_tok
        yield "", p_tok, c_tok


@dataclass(slots=True)
class ModelRoute:
    provider: LLMProvider
    model: str


class LLMRouter:
    """Custom model router with complexity tiering, automatic fallback, and cooldown tracking."""

    def __init__(
        self,
        *,
        fast_routes: list[ModelRoute],
        strong_routes: list[ModelRoute],
        cooldown_seconds: float = 30.0,
    ):
        self.fast_routes = fast_routes
        self.strong_routes = strong_routes
        self.cooldown_seconds = cooldown_seconds
        self._unhealthy_until: dict[tuple[str, str], float] = {}

    @staticmethod
    def classify_complexity(query: str, history_len: int = 0) -> Literal["fast", "strong"]:
        if len(query.split()) > 28 or query.count("?") > 1 or history_len >= 4:
            return "strong"
        if _COMPLEX_KEYWORDS.search(query):
            return "strong"
        return "fast"

    def _ordered_routes(self, tier: Literal["fast", "strong"]) -> list[ModelRoute]:
        primary = self.strong_routes if tier == "strong" else self.fast_routes
        secondary = self.fast_routes if tier == "strong" else self.strong_routes
        now = time.monotonic()

        seen: set[tuple[str, str]] = set()
        healthy: list[ModelRoute] = []
        cooling: list[ModelRoute] = []
        for r in [*primary, *secondary]:
            key = (r.provider.name, r.model)
            if key in seen:
                continue
            seen.add(key)
            if self._unhealthy_until.get(key, 0.0) > now:
                cooling.append(r)
            else:
                healthy.append(r)
        # Try healthy routes first, then cooling routes as last resort so requests don't fail unnecessarily.
        return [*healthy, *cooling]

    def _mark_failed(self, route: ModelRoute) -> None:
        self._unhealthy_until[(route.provider.name, route.model)] = time.monotonic() + self.cooldown_seconds

    def _mark_healthy(self, route: ModelRoute) -> None:
        self._unhealthy_until.pop((route.provider.name, route.model), None)

    def generate(
        self,
        *,
        messages: list[LLMMessage],
        system_prompt: str = "",
        complexity: Literal["auto", "fast", "strong"] = "auto",
        history_len: int = 0,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> LLMResult:
        tier: Literal["fast", "strong"] = (
            self.classify_complexity(messages[-1].content if messages else "", history_len)
            if complexity == "auto"
            else complexity
        )
        routes = self._ordered_routes(tier)
        if not routes:
            raise RuntimeError("No LLM routes configured")

        errors: list[str] = []
        for idx, route in enumerate(routes):
            started = time.perf_counter()
            with traced_span("llm.generate", {"provider": route.provider.name, "model": route.model, "tier": tier}):
                try:
                    text, p_tok, c_tok = route.provider.generate(
                        model=route.model,
                        messages=messages,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    self._mark_healthy(route)
                    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
                    return LLMResult(
                        text=text,
                        model=route.model,
                        provider=route.provider.name,
                        route_tier=tier,
                        fallback_used=idx > 0,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        estimated_cost_usd=estimate_cost_usd(route.model, p_tok, c_tok),
                        latency_ms=elapsed_ms,
                    )
                except Exception as exc:
                    self._mark_failed(route)
                    errors.append(f"{route.provider.name}/{route.model}: {exc}")

        raise RuntimeError("All LLM routes failed: " + " | ".join(errors))

    def stream(
        self,
        *,
        messages: list[LLMMessage],
        system_prompt: str = "",
        complexity: Literal["auto", "fast", "strong"] = "auto",
        history_len: int = 0,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> Iterator[LLMStreamEvent]:
        tier: Literal["fast", "strong"] = (
            self.classify_complexity(messages[-1].content if messages else "", history_len)
            if complexity == "auto"
            else complexity
        )
        routes = self._ordered_routes(tier)
        if not routes:
            raise RuntimeError("No LLM routes configured")

        errors: list[str] = []
        for idx, route in enumerate(routes):
            started = time.perf_counter()
            emitted_any = False
            chunks: list[str] = []
            p_tok = 0
            c_tok = 0
            try:
                for delta, pt, ct in route.provider.stream(
                    model=route.model,
                    messages=messages,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ):
                    p_tok = pt or p_tok
                    c_tok = ct or c_tok
                    if delta:
                        emitted_any = True
                        chunks.append(delta)
                        yield LLMStreamEvent(delta_text=delta, done=False)

                if not emitted_any:
                    raise RuntimeError(f"Empty stream from {route.provider.name}/{route.model}")

                self._mark_healthy(route)
                full_text = "".join(chunks).strip()
                elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
                yield LLMStreamEvent(
                    delta_text="",
                    done=True,
                    result=LLMResult(
                        text=full_text,
                        model=route.model,
                        provider=route.provider.name,
                        route_tier=tier,
                        fallback_used=idx > 0,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        estimated_cost_usd=estimate_cost_usd(route.model, p_tok, c_tok),
                        latency_ms=elapsed_ms,
                    ),
                )
                return
            except Exception as exc:
                self._mark_failed(route)
                errors.append(f"{route.provider.name}/{route.model}: {exc}")
                # Do not fall back mid-stream once tokens have already been sent to the caller.
                if emitted_any:
                    raise RuntimeError("Stream interrupted mid-response: " + " | ".join(errors)) from exc

        raise RuntimeError("All LLM routes failed: " + " | ".join(errors))
