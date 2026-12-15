import asyncio
import logging
from uuid import UUID

import pytest


def test_disabled_lifespan_does_not_start_exporter(monkeypatch):
    from backend.utils import chat_metrics

    monkeypatch.delenv("CHAT_METRICS_ENABLED", raising=False)
    monkeypatch.setenv("OTEL_METRICS_EXPORTER", "otlp")
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "otlp")
    monkeypatch.setenv("OTEL_LOGS_EXPORTER", "otlp")

    def unexpected_exporter(*args, **kwargs):
        pytest.fail("Disabled chat metrics attempted to start the exporter")

    monkeypatch.setattr(chat_metrics, "_export_reader", unexpected_exporter)

    async def run():
        async with chat_metrics.chat_metrics_lifespan():
            chat_metrics.metrics.add(
                "chat_turns", origin="workflow", outcome="answer", eligibility="success"
            )

    asyncio.run(run())


def test_open_metrics_have_fixed_resource_buckets_and_labels(monkeypatch):
    sdk = pytest.importorskip("opentelemetry.sdk.metrics.export")
    from backend.utils.chat_metrics import ChatMetrics

    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "private=resource-sentinel")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "service-sentinel")
    monkeypatch.setenv("OTEL_METRICS_EXEMPLAR_FILTER", "always_on")
    first_reader = sdk.InMemoryMetricReader()
    other_reader = sdk.InMemoryMetricReader()
    metrics = ChatMetrics()
    metrics.attach(first_reader)
    other = ChatMetrics()
    other.attach(other_reader)
    try:
        metrics.record("chat_first_useful_duration", 0.2, origin="workflow")
        metrics.record(
            "chat_first_useful_duration",
            2,
            origin="cache",
            user_id="label-sentinel",
        )
        metrics.add("chat_tokens", 0, field="input")
        metrics.add("chat_tokens", 20, field="input")
        other.record("chat_first_useful_duration", 3, origin="workflow")
        first = first_reader.get_metrics_data().resource_metrics[0]
        second = other_reader.get_metrics_data().resource_metrics[0]
        attributes = first.resource.attributes
        assert set(attributes) == {"service.name", "service.instance.id"}
        assert attributes["service.name"] == "remnote-graph-rag"
        UUID(attributes["service.instance.id"], version=4)
        assert attributes == second.resource.attributes
        assert (
            attributes
            == first_reader.get_metrics_data().resource_metrics[0].resource.attributes
        )

        instruments = {item.name: item for item in first.scope_metrics[0].metrics}
        duration = instruments["chat_first_useful_duration"]
        assert duration.unit == "s"
        assert (
            duration.data.aggregation_temporality
            == sdk.AggregationTemporality.CUMULATIVE
        )
        points = {
            point.attributes["origin"]: point for point in duration.data.data_points
        }
        assert points["workflow"].explicit_bounds == (
            0.05,
            0.1,
            0.25,
            0.5,
            1,
            2,
            5,
            10,
            20,
            30,
            60,
            120,
        )
        assert points["workflow"].sum == 0.2
        assert points["workflow"].count == 1
        assert not points["workflow"].exemplars
        assert points["cache"].attributes == {"origin": "cache"}
        tokens = instruments["chat_tokens"]
        assert tokens.unit == "{token}"
        assert tokens.data.is_monotonic
        assert tokens.data.data_points[0].value == 20
    finally:
        metrics.shutdown()
        other.shutdown()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CHAT_METRICS_ENDPOINT", "https://host.invalid/base"),
        ("CHAT_METRICS_ENDPOINT", "https://user:secret@host.invalid/v1/metrics"),
        ("CHAT_METRICS_HEADERS", "authorization=hello%0D%0Asecret"),
        ("CHAT_METRICS_HEADERS", "authorization=a,Authorization=b"),
        ("CHAT_METRICS_INTERVAL_SECONDS", "NaN"),
        ("OTEL_EXPORTER_OTLP_METRICS_HEADERS", "authorization=ambient-sentinel"),
    ],
)
def test_invalid_configuration_stays_disabled(monkeypatch, caplog, name, value):
    from backend.utils import chat_metrics

    monkeypatch.setenv("CHAT_METRICS_ENABLED", "true")
    monkeypatch.setenv("CHAT_METRICS_ENDPOINT", "http://host.invalid/v1/metrics")
    monkeypatch.setenv(name, value)

    def unexpected_exporter(*args, **kwargs):
        pytest.fail("Invalid settings attempted to start the exporter")

    monkeypatch.setattr(chat_metrics, "_export_reader", unexpected_exporter)

    async def run():
        async with chat_metrics.chat_metrics_lifespan():
            chat_metrics.metrics.record("chat_delivery_duration", 0.3, origin="cache")

    with caplog.at_level(logging.WARNING):
        asyncio.run(run())
    assert "chat_metrics_start_failed" in caplog.text
    assert value not in caplog.text


def test_periodic_otlp_shutdown_sends_cumulative_metrics_without_raw_errors(
    monkeypatch, caplog
):
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.metric_exporter")
    from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
        ExportMetricsServiceRequest,
    )
    from requests import Response, Session

    from backend.utils import chat_metrics

    monkeypatch.setenv("CHAT_METRICS_ENABLED", "true")
    endpoint = "https://prometheus.invalid/api/v1/otlp/v1/metrics"
    monkeypatch.setenv("CHAT_METRICS_ENDPOINT", endpoint)
    monkeypatch.setenv("CHAT_METRICS_HEADERS", "authorization=Basic%20dummy=token")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "https://ambient.invalid")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_TEMPORALITY_PREFERENCE", "DELTA")
    monkeypatch.setenv(
        "OTEL_EXPORTER_OTLP_METRICS_DEFAULT_HISTOGRAM_AGGREGATION",
        "BASE2_EXPONENTIAL_BUCKET_HISTOGRAM",
    )
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "otlp")
    monkeypatch.setenv("OTEL_LOGS_EXPORTER", "otlp")

    attempts = []

    def fake_request(_session, **kwargs):
        attempts.append(kwargs)
        response = Response()
        response.status_code = 403
        response.reason = "private-response-sentinel"
        return response

    monkeypatch.setattr(Session, "request", fake_request)

    async def run():
        async with chat_metrics.chat_metrics_lifespan():
            chat_metrics.metrics.record("chat_delivery_duration", 0.03, origin="cache")
            assert not attempts

    with caplog.at_level(logging.WARNING):
        asyncio.run(run())

    assert len(attempts) == 1
    attempt = attempts[0]
    assert attempt["url"] == endpoint
    assert attempt["headers"]["authorization"] == "Basic dummy=token"
    assert attempt["allow_redirects"] is False
    body = ExportMetricsServiceRequest.FromString(attempt["data"])
    histogram = body.resource_metrics[0].scope_metrics[0].metrics[0].histogram
    assert histogram.aggregation_temporality == 2
    assert histogram.data_points[0].count == 1
    assert histogram.data_points[0].explicit_bounds[0] == 0.05
    assert not histogram.data_points[0].exemplars
    assert "chat_metrics_export_failed" in caplog.text
    assert "private-response-sentinel" not in caplog.text
    assert endpoint not in caplog.text
    assert "dummy=token" not in caplog.text


def test_preloaded_worker_processes_get_distinct_writer_ids(monkeypatch):
    sdk = pytest.importorskip("opentelemetry.sdk.metrics.export")
    from backend.utils import chat_metrics

    first_reader = sdk.InMemoryMetricReader()
    first = chat_metrics.ChatMetrics()
    first.attach(first_reader)
    monkeypatch.setattr(chat_metrics.os, "getpid", lambda: 9_876_543)
    worker_reader = sdk.InMemoryMetricReader()
    worker = chat_metrics.ChatMetrics()
    worker.attach(worker_reader)
    try:
        first.record("chat_delivery_duration", 1, origin="workflow")
        worker.record("chat_delivery_duration", 1, origin="workflow")
        first_attributes = (
            first_reader.get_metrics_data().resource_metrics[0].resource.attributes
        )
        worker_attributes = (
            worker_reader.get_metrics_data().resource_metrics[0].resource.attributes
        )
        assert (
            first_attributes["service.instance.id"]
            != worker_attributes["service.instance.id"]
        )
    finally:
        first.shutdown()
        worker.shutdown()


def test_unavailable_exporter_leaves_lifespan_operational(monkeypatch, caplog):
    from backend.utils import chat_metrics

    monkeypatch.setenv("CHAT_METRICS_ENABLED", "true")
    monkeypatch.setenv("CHAT_METRICS_ENDPOINT", "http://host.invalid/v1/metrics")

    def missing_exporter(*args, **kwargs):
        raise ImportError("private-import-sentinel")

    monkeypatch.setattr(chat_metrics, "_export_reader", missing_exporter)

    async def run():
        async with chat_metrics.chat_metrics_lifespan():
            chat_metrics.metrics.record("chat_delivery_duration", 0.3, origin="cache")
            return "delivered"

    with caplog.at_level(logging.WARNING):
        assert asyncio.run(run()) == "delivered"
    assert "chat_metrics_start_failed" in caplog.text
    assert "private-import-sentinel" not in caplog.text


def test_shutdown_budget_does_not_wait_for_stalled_export(monkeypatch):
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.metric_exporter")
    from threading import Event
    from time import monotonic

    from requests import Response, Session

    from backend.utils import chat_metrics

    monkeypatch.setenv("CHAT_METRICS_ENABLED", "true")
    monkeypatch.setenv("CHAT_METRICS_ENDPOINT", "http://host.invalid/v1/metrics")
    monkeypatch.setenv("CHAT_METRICS_INTERVAL_SECONDS", "0.02")
    monkeypatch.setattr(chat_metrics, "_SHUTDOWN_TIMEOUT_MILLIS", 50)
    entered = Event()
    release = Event()
    finished = Event()

    def stalled_request(_session, **kwargs):
        entered.set()
        release.wait(3)
        response = Response()
        response.status_code = 200
        finished.set()
        return response

    monkeypatch.setattr(Session, "request", stalled_request)

    async def run():
        async with chat_metrics.chat_metrics_lifespan():
            chat_metrics.metrics.record("chat_delivery_duration", 0.3, origin="cache")
            assert await asyncio.to_thread(entered.wait, 1)
            shutdown_start = monotonic()
        return monotonic() - shutdown_start

    try:
        elapsed = asyncio.run(run())
        assert elapsed < 1
        assert not finished.is_set()
    finally:
        release.set()
        assert finished.wait(1)


def test_reflex_runs_registered_metrics_lifespan(monkeypatch):
    sdk = pytest.importorskip("opentelemetry.sdk.metrics.export")
    from app.app import app
    from backend.utils import chat_metrics

    monkeypatch.setenv("CHAT_METRICS_ENABLED", "true")
    monkeypatch.setenv("CHAT_METRICS_ENDPOINT", "http://host.invalid/v1/metrics")
    reader = sdk.InMemoryMetricReader()
    monkeypatch.setattr(chat_metrics, "_export_reader", lambda *args: reader)

    async def run():
        async with app._run_lifespan_tasks(app._api):
            chat_metrics.metrics.record("chat_delivery_duration", 0.3, origin="cache")
            first = reader.get_metrics_data().resource_metrics[0].scope_metrics[0]
            assert first.metrics[0].data.data_points[0].count == 1
        chat_metrics.metrics.record("chat_delivery_duration", 0.4, origin="cache")
        last = reader.get_metrics_data().resource_metrics[0].scope_metrics[0]
        assert last.metrics[0].data.data_points[0].count == 1

    asyncio.run(run())


def test_same_otlp_writer_recovers_cumulative_chat_metrics_after_export_failure(
    monkeypatch, caplog
):
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.metric_exporter")
    from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
        ExportMetricsServiceRequest,
    )
    from requests import Response, Session

    from backend.configs.chat_limits import ChatLimitsSettings
    from backend.utils import chat_metrics
    from backend.utils.chat_limits import ChatLimitService
    from scripts.smoke_chat_observability import submit

    endpoint = "http://prometheus.invalid/api/v1/otlp/v1/metrics"
    monkeypatch.setenv("CHAT_METRICS_ENABLED", "true")
    monkeypatch.setenv("CHAT_METRICS_ENDPOINT", endpoint)
    monkeypatch.setenv("CHAT_METRICS_INTERVAL_SECONDS", "3600")
    attempts = []
    status = 200

    def fake_request(_session, **kwargs):
        assert kwargs["url"] == endpoint
        body = ExportMetricsServiceRequest.FromString(kwargs["data"])
        attempts.append((status, body))
        response = Response()
        response.status_code = status
        response.reason = "private-receiver-detail"
        return response

    monkeypatch.setattr(Session, "request", fake_request)
    limits = ChatLimitService(
        settings=ChatLimitsSettings(_env_file=None, shared_quotas_enabled=False)
    )
    # Drive the real periodic reader's collection path synchronously so that each
    # captured export corresponds to a known submit and receiver state.
    reader = chat_metrics._export_reader(*chat_metrics._export_settings())
    monkeypatch.setattr(chat_metrics, "_export_reader", lambda *args: reader)

    async def run():
        nonlocal status
        async with chat_metrics.chat_metrics_lifespan():
            for next_status in (200, 403, 200):
                status = next_status
                state = await submit(limits)
                assert state.messages[-1].content == "SYNTHETIC_ANSWER"
                reader.force_flush()
                assert attempts[-1][0] == next_status

    with caplog.at_level(logging.WARNING):
        asyncio.run(run())

    assert [code for code, _ in attempts] == [200, 403, 200, 200]
    writer_ids = set()
    start_times = set()
    turn_counts = []
    latency_counts = []
    for _, body in attempts:
        (resource,) = body.resource_metrics
        writer_ids.add(
            next(
                attribute.value.string_value
                for attribute in resource.resource.attributes
                if attribute.key == "service.instance.id"
            )
        )
        instruments = {
            metric.name: metric
            for scope in resource.scope_metrics
            for metric in scope.metrics
        }
        counter = instruments["chat_turns"].sum
        assert counter.aggregation_temporality == 2
        (turn,) = counter.data_points
        start_times.add(turn.start_time_unix_nano)
        turn_counts.append(turn.as_int)
        (latency,) = instruments["chat_delivery_duration"].histogram.data_points
        latency_counts.append(latency.count)

    assert len(writer_ids) == len(start_times) == 1
    assert turn_counts == latency_counts == [1, 2, 3, 3]
    assert caplog.text.count("chat_metrics_export_failed") == 1
    assert "private-receiver-detail" not in caplog.text


def test_plain_http_with_export_headers_stays_disabled(monkeypatch, caplog):
    from backend.utils import chat_metrics

    monkeypatch.setenv("CHAT_METRICS_ENABLED", "true")
    monkeypatch.setenv("CHAT_METRICS_ENDPOINT", "http://prometheus.invalid/v1/metrics")
    monkeypatch.setenv("CHAT_METRICS_HEADERS", "authorization=Basic%20synthetic-auth")

    def unexpected_exporter(*args):
        pytest.fail("Cleartext authentication reached exporter construction")

    monkeypatch.setattr(chat_metrics, "_export_reader", unexpected_exporter)

    async def run():
        async with chat_metrics.chat_metrics_lifespan():
            pass

    asyncio.run(run())
    assert "chat_metrics_start_failed" in caplog.text
    assert "synthetic-auth" not in caplog.text
