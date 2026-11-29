"""Opt-in metrics for the Reflex serving process."""

import asyncio
import logging
import os
import re
from contextlib import asynccontextmanager
from functools import lru_cache
from threading import TIMEOUT_MAX
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit
from uuid import uuid4

if TYPE_CHECKING:
    from opentelemetry.sdk.metrics import Counter, Histogram, MeterProvider
    from opentelemetry.sdk.metrics.export import MetricReader

_LOG = logging.getLogger(__name__)
_SERVICE_NAME = "remnote-graph-rag"
_EXPORT_TIMEOUT_SECONDS = 3
_SHUTDOWN_TIMEOUT_MILLIS = 4_000
_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120)
_COUNTERS = {
    "chat_turns": ("{turn}", ("origin", "outcome", "eligibility")),
    "chat_provider_attempts": (
        "{attempt}",
        ("kind", "provider", "role", "result", "attempt"),
    ),
    "chat_reservations_rejected": ("{reservation}", ("kind", "provider", "role")),
    "chat_fallbacks": ("{fallback}", ("cause",)),
    "chat_length_stops": ("{stop}", ("provider", "role")),
    "chat_token_coverage": ("{observation}", ("field", "coverage")),
    "chat_tokens": ("{token}", ("field",)),
}
_HISTOGRAMS = {
    "chat_admission_duration": ("result",),
    "chat_first_useful_duration": ("origin",),
    "chat_delivery_duration": ("origin",),
    "chat_stage_duration": ("kind", "stage", "outcome"),
}
_HEADER_NAME = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_HEADER_VALUE = re.compile(r"[\x21-\x7e][\x20-\x7e]*")
_AMBIENT_TRANSPORT_OPTIONS = (
    "HEADERS",
    "CERTIFICATE",
    "CLIENT_KEY",
    "CLIENT_CERTIFICATE",
)


@lru_cache(maxsize=1)
def _writer_id(_process_id: int) -> str:
    # A preloaded module can be inherited by multiple serving workers.
    return uuid4().hex


class ChatMetrics:
    """Record bounded signals to a private provider while serving metrics are enabled."""

    def __init__(self) -> None:
        self._provider: MeterProvider | None = None
        self._counters: dict[str, Counter] = {}
        self._histograms: dict[str, Histogram] = {}

    def attach(self, reader: "MetricReader") -> None:
        from opentelemetry.sdk.metrics import AlwaysOffExemplarFilter, MeterProvider
        from opentelemetry.sdk.metrics.view import (
            ExplicitBucketHistogramAggregation,
            View,
        )
        from opentelemetry.sdk.resources import Resource

        if self._provider is not None:
            raise RuntimeError("Chat metrics already started")

        # Construct the resource directly to bypass ambient resource detectors.
        provider = MeterProvider(
            metric_readers=[reader],
            resource=Resource(
                {
                    "service.name": _SERVICE_NAME,
                    "service.instance.id": _writer_id(os.getpid()),
                }
            ),
            exemplar_filter=AlwaysOffExemplarFilter(),
            shutdown_on_exit=False,
            views=[
                View(
                    instrument_name=name,
                    aggregation=ExplicitBucketHistogramAggregation(_BUCKETS),
                )
                for name in _HISTOGRAMS
            ],
        )
        meter = provider.get_meter(_SERVICE_NAME)
        counters = {
            name: meter.create_counter(name, unit=unit)
            for name, (unit, _) in _COUNTERS.items()
        }
        histograms = {
            name: meter.create_histogram(name, unit="s") for name in _HISTOGRAMS
        }
        self._counters = counters
        self._histograms = histograms
        self._provider = provider

    def add(self, name: str, amount: int = 1, **labels: str) -> None:
        if counter := self._counters.get(name):
            attributes = {
                key: labels[key] for key in _COUNTERS[name][1] if key in labels
            }
            try:
                counter.add(amount, attributes)
            except Exception:
                _LOG.warning("chat_metrics_record_failed")

    def record(self, name: str, seconds: float, **labels: str) -> None:
        if histogram := self._histograms.get(name):
            attributes = {
                key: labels[key] for key in _HISTOGRAMS[name] if key in labels
            }
            try:
                histogram.record(seconds, attributes)
            except Exception:
                _LOG.warning("chat_metrics_record_failed")

    def shutdown(self) -> None:
        provider = self._provider
        self._provider = None
        self._counters = {}
        self._histograms = {}
        if provider is not None:
            try:
                provider.shutdown(timeout_millis=_SHUTDOWN_TIMEOUT_MILLIS)
            except Exception:
                _LOG.warning("chat_metrics_shutdown_failed")


metrics = ChatMetrics()


def _export_settings() -> tuple[str, dict[str, str], float]:
    endpoint = os.environ.get("CHAT_METRICS_ENDPOINT", "").strip()
    url = urlsplit(endpoint)
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.port == 0
        or url.username is not None
        or not url.path.endswith("/v1/metrics")
        or url.query
        or url.fragment
        or any(character.isspace() or ord(character) < 32 for character in endpoint)
    ):
        raise ValueError("Invalid chat metrics endpoint")

    interval = float(os.environ.get("CHAT_METRICS_INTERVAL_SECONDS", "60"))
    if not 0 < interval <= TIMEOUT_MAX:
        raise ValueError("Invalid chat metrics interval")

    headers = {}
    if raw_headers := os.environ.get("CHAT_METRICS_HEADERS", "").strip():
        for item in raw_headers.split(","):
            name, _, value = item.partition("=")
            name = name.strip().lower()
            value = unquote(value.strip(), errors="strict")
            if (
                not _HEADER_NAME.fullmatch(name)
                or not _HEADER_VALUE.fullmatch(value)
                or name in headers
            ):
                raise ValueError("Invalid chat metrics header")
            headers[name] = value

    if headers and url.scheme != "https":
        raise ValueError("Chat metrics headers require HTTPS")

    # The pinned exporter merges ambient headers and TLS options even with explicit
    # constructor settings. Reject those inputs before the SDK can read them.
    if any(
        os.environ.get(f"OTEL_EXPORTER_OTLP{signal}_{option}")
        for signal in ("", "_METRICS")
        for option in _AMBIENT_TRANSPORT_OPTIONS
    ):
        raise ValueError("Conflicting OTLP transport environment")

    return endpoint, headers, interval


def _discard_sdk_export_log(_record: logging.LogRecord) -> bool:
    return False


def _export_reader(
    endpoint: str, headers: dict[str, str], interval: float
) -> "MetricReader":
    from opentelemetry.exporter.otlp.proto.http import Compression
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
        OTLPMetricExporter,
    )
    from opentelemetry.metrics import NoOpMeterProvider
    from opentelemetry.sdk.metrics import Counter, Histogram
    from opentelemetry.sdk.metrics.export import (
        AggregationTemporality,
        MetricExportResult,
        PeriodicExportingMetricReader,
    )
    from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation
    from requests import Session

    # The SDK's error messages can include URLs or server-controlled reason text.
    logging.getLogger(OTLPMetricExporter.__module__).addFilter(_discard_sdk_export_log)

    class Exporter(OTLPMetricExporter):
        def export(self, *args, **kwargs):
            try:
                result = super().export(*args, **kwargs)
            except Exception:
                result = MetricExportResult.FAILURE
            if result == MetricExportResult.FAILURE:
                _LOG.warning("chat_metrics_export_failed")
            return result

    session = Session()
    session.trust_env = False
    session.max_redirects = 0
    exporter = Exporter(
        endpoint=endpoint,
        headers=headers,
        session=session,
        timeout=_EXPORT_TIMEOUT_SECONDS,
        compression=Compression.NoCompression,
        preferred_temporality={
            Counter: AggregationTemporality.CUMULATIVE,
            Histogram: AggregationTemporality.CUMULATIVE,
        },
        preferred_aggregation={Histogram: ExplicitBucketHistogramAggregation(_BUCKETS)},
        meter_provider=NoOpMeterProvider(),
    )
    return PeriodicExportingMetricReader(
        exporter,
        export_interval_millis=interval * 1_000,
        export_timeout_millis=_EXPORT_TIMEOUT_SECONDS * 1_000,
    )


@asynccontextmanager
async def chat_metrics_lifespan():
    """Set up the optional background reader and let it collect once on shutdown."""
    started = False
    if (
        os.environ.get("CHAT_METRICS_ENABLED", "").strip().lower() == "true"
        and metrics._provider is None
    ):
        reader = None
        try:
            reader = _export_reader(*_export_settings())
            metrics.attach(reader)
            started = True
        except Exception:
            _LOG.warning("chat_metrics_start_failed")
            if reader is not None:
                try:
                    reader.shutdown(timeout_millis=_SHUTDOWN_TIMEOUT_MILLIS)
                except Exception:
                    _LOG.warning("chat_metrics_shutdown_failed")
    try:
        yield
    finally:
        if started:
            await asyncio.to_thread(metrics.shutdown)
