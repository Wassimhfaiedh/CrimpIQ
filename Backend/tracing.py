"""OpenTelemetry tracing; local Jaeger receives OTLP over gRPC."""
import os
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor


def configure_tracing(app):
    provider = TracerProvider(resource=Resource.create({
        'service.name': 'crimpiq-backend',
        'service.version': app.version,
    }))
    exporter = OTLPSpanExporter(
        endpoint=os.getenv('OTEL_EXPORTER_OTLP_ENDPOINT', 'http://127.0.0.1:4317'),
        timeout=5,
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    FastAPIInstrumentor.instrument_app(
        app, tracer_provider=provider,
        excluded_urls=r'.*/metrics(?:\?.*)?$,.*\/health(?:\?.*)?$',
    )
    # TracerProvider registers its own atexit shutdown by default.
    # Avoid legacy FastAPI event APIs for compatibility.
    return provider.get_tracer('crimpiq.backend')
