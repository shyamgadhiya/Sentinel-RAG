from contextlib import contextmanager
from typing import Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor


_INITIALIZED = False


def init_telemetry(service_name: str, export_console: bool = False) -> None:
    """Configure OpenTelemetry tracer provider once per process."""
    global _INITIALIZED
    if _INITIALIZED:
        return
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if export_console:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    _INITIALIZED = True


def get_tracer(name: str = "rag-platform") -> trace.Tracer:
    return trace.get_tracer(name)


def current_trace_id_hex() -> str:
    span = trace.get_current_span()
    ctx = span.get_span_context()
    if ctx and ctx.is_valid:
        return format(ctx.trace_id, "032x")
    return ""


@contextmanager
def traced_span(name: str, attributes: dict | None = None) -> Iterator[trace.Span]:
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    span.set_attribute(k, v)
        yield span
