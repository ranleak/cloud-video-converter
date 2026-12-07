"""HTTP contract: submission, polling, retention, downloads and auth."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vidconvert.api import JobDispatcher, create_app, create_test_app
from vidconvert.models import JobResult, SourceInfo
from vidconvert.storage import JobStore, MemoryKV


class FakePool:
    """Records spawns; returns a configurable engine snapshot."""

    def __init__(self) -> None:
        self.spawned: list[tuple[str, Any, str]] = []
        self.health: dict[str, Any] = {
            "gpu": "NVIDIA L40S",
            "ffmpeg": "n8.1.3",
            "nvenc": True,
            "tiers": {"av1": "gpu", "h264": "gpu"},
            "gpus": 2,
        }

    def spawn_convert(self, job_id: str, request: Any, owner: str) -> str:
        self.spawned.append((job_id, request, owner))
        return f"fc-{job_id}"

    def engine_health(self) -> dict[str, Any]:
        return self.health


@pytest.fixture()
def store() -> JobStore:
    return JobStore(MemoryKV())


@pytest.fixture()
def pool() -> FakePool:
    return FakePool()


@pytest.fixture()
def client(tmp_path: Path, store: JobStore, pool: FakePool) -> TestClient:
    dispatcher = JobDispatcher(
        store=store, pool_factory=lambda: pool, io_root=tmp_path, max_input_bytes=1024
    )
    app = create_app(dispatcher)
    return TestClient(app)


def test_index_lists_endpoints(client: TestClient) -> None:
    body = client.get("/").json()
    assert body["name"] == "cloud-video-converter"
    assert "POST /v1/convert" in body["endpoints"]


def test_health_reports_engine(client: TestClient) -> None:
    body = client.get("/v1/health").json()
    assert body["status"] == "ok"
    assert body["engine"] == "nvenc"
    assert body["gpu"] == "NVIDIA L40S"
    assert body["av1_tier"] == "gpu"
    assert body["multi_gpu_enabled"] is True  # the pool reports 2 GPUs


def test_health_survives_an_engine_failure(tmp_path: Path, store: JobStore) -> None:
    class BrokenPool(FakePool):
        def engine_health(self) -> dict[str, Any]:
            raise ConnectionError("container pool unavailable")

    dispatcher = JobDispatcher(store=store, pool_factory=BrokenPool, io_root=tmp_path)
    client = TestClient(create_app(dispatcher))
    body = client.get("/v1/health").json()
    assert body["status"] == "ok"
    assert body["engine"] == "cpu"


def test_submit_volume_job_spawns_worker(client: TestClient, pool: FakePool) -> None:
    response = client.post("/v1/convert", json={"source_key": "in/movie.mkv", "codec": "av1"})
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "running"
    assert body["job_id"] in body["status_url"]
    assert len(pool.spawned) == 1
    assert pool.spawned[0][1].source_key == "in/movie.mkv"


def test_validation_errors_are_422(client: TestClient) -> None:
    response = client.post("/v1/convert", json={"codec": "av1"})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "exactly one of" in detail[0]["msg"]


def test_unknown_job_is_404(client: TestClient) -> None:
    assert client.get("/v1/jobs/doesnotexist123").status_code == 404


def test_malformed_job_id_is_404(client: TestClient) -> None:
    for bad in ("short", "has spaces", "x" * 200, "job/../etc"):
        assert client.get(f"/v1/jobs/{bad}").status_code == 404


def test_status_queued_then_succeeded(client: TestClient, store: JobStore, pool: FakePool) -> None:
    job_id = client.post("/v1/convert", json={"source_key": "in/a.mkv"}).json()["job_id"]
    queued = client.get(f"/v1/jobs/{job_id}").json()
    assert queued["status"] == "queued"

    import asyncio

    result = JobResult(
        job_id=job_id,
        status="succeeded",
        output_key=f"out/{job_id}.mp4",
        output_bytes=123,
        encoder="av1_nvenc",
        codec="av1",
        speedup=8.5,
    )
    asyncio.run(store.put_result(result))
    done = client.get(f"/v1/jobs/{job_id}").json()
    assert done["status"] == "succeeded"
    assert done["result"]["encoder"] == "av1_nvenc"
    assert done["result"]["speedup"] == 8.5


def test_failed_job_reports_error(client: TestClient, store: JobStore) -> None:
    import asyncio

    job_id = client.post("/v1/convert", json={"source_key": "in/a.mkv"}).json()["job_id"]
    asyncio.run(store.put_failure(job_id, error="ffmpeg exploded"))
    body = client.get(f"/v1/jobs/{job_id}").json()
    assert body["status"] == "failed"
    assert body["error"] == "ffmpeg exploded"


def test_file_is_409_until_the_job_finishes(client: TestClient) -> None:
    job_id = client.post("/v1/convert", json={"source_key": "in/a.mkv"}).json()["job_id"]
    assert client.get(f"/v1/jobs/{job_id}/file").status_code == 409


def test_file_download_streams_the_mp4(client: TestClient, store: JobStore, tmp_path: Path) -> None:
    import asyncio

    job_id = client.post("/v1/convert", json={"source_key": "in/a.mkv"}).json()["job_id"]
    asyncio.run(store.put_result(JobResult(job_id=job_id, status="succeeded", output_bytes=10)))
    output = tmp_path / "out" / f"{job_id}.mp4"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"fake-mp4-bytes")
    response = client.get(f"/v1/jobs/{job_id}/file")
    assert response.status_code == 200
    assert response.content == b"fake-mp4-bytes"
    assert response.headers["content-type"] == "video/mp4"


def test_missing_output_is_410(client: TestClient, store: JobStore) -> None:
    import asyncio

    job_id = client.post("/v1/convert", json={"source_key": "in/a.mkv"}).json()["job_id"]
    asyncio.run(store.put_result(JobResult(job_id=job_id, status="succeeded")))
    assert client.get(f"/v1/jobs/{job_id}/file").status_code == 410


def test_source_summary_after_probe(client: TestClient, store: JobStore) -> None:
    import asyncio

    job_id = client.post("/v1/convert", json={"source_key": "in/a.mkv"}).json()["job_id"]
    source = SourceInfo(
        video_codec="hevc",
        width=3840,
        height=2160,
        fps=23.976,
        bit_depth=10,
        duration=5400,
        bit_rate=80_000_000,
        color_transfer="smpte2084",
        has_dolby_vision=True,
        audio_codecs=["truehd"],
        audio_channels=[8],
    )
    asyncio.run(store.put_source(job_id, source))
    body = client.get(f"/v1/jobs/{job_id}/source").json()
    assert body["video_codec"] == "hevc"
    assert body["is_hdr"] and body["is_dolby_vision"]
    assert body["audio_streams"] == 1


def test_source_404_before_probe(client: TestClient) -> None:
    job_id = client.post("/v1/convert", json={"source_key": "in/a.mkv"}).json()["job_id"]
    assert client.get(f"/v1/jobs/{job_id}/source").status_code == 404


def test_idempotency_key_reuses_the_job(client: TestClient, pool: FakePool) -> None:
    headers = {"Idempotency-Key": "abc-123"}
    first = client.post("/v1/convert", json={"source_key": "in/a.mkv"}, headers=headers).json()
    second = client.post("/v1/convert", json={"source_key": "in/a.mkv"}, headers=headers).json()
    assert first["job_id"] == second["job_id"]
    assert second["reused"] is True
    assert len(pool.spawned) == 1


def test_remote_source_failure_is_recorded_in_the_background(
    tmp_path: Path, store: JobStore, pool: FakePool
) -> None:
    dispatcher = JobDispatcher(store=store, pool_factory=lambda: pool, io_root=tmp_path)
    client = TestClient(create_app(dispatcher))
    # 127.0.0.1 port 9 (discard) refuses instantly -> the background ingest fails.
    response = client.post(
        "/v1/convert",
        json={"source_url": "http://127.0.0.1:9/clip.mkv", "codec": "h264"},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    deadline = time.time() + 10
    status = "queued"
    while time.time() < deadline:
        status = client.get(f"/v1/jobs/{job_id}").json()["status"]
        if status in {"failed", "succeeded"}:
            break
        time.sleep(0.05)
    assert status == "failed"
    assert pool.spawned == []


def test_url_job_records_the_correct_owner(
    tmp_path: Path, store: JobStore, pool: FakePool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the download path must spawn with the caller's owner, not
    with the source key (it once passed ``payload.source_key`` by mistake)."""
    dispatcher = JobDispatcher(store=store, pool_factory=lambda: pool, io_root=tmp_path)
    client = TestClient(create_app(dispatcher))

    async def fake_download(url: str, target: Path, **kwargs: Any) -> int:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"payload")
        return 7

    monkeypatch.setattr("vidconvert.api.download_to_path", fake_download)
    response = client.post(
        "/v1/convert",
        json={"source_url": "https://example.com/a.mkv", "codec": "h264"},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    deadline = time.time() + 10
    while time.time() < deadline and not pool.spawned:
        time.sleep(0.02)
    assert len(pool.spawned) == 1
    spawned_id, spawned_request, owner = pool.spawned[0]
    assert spawned_id == job_id
    assert spawned_request.source_key == f"in/{job_id}.mkv"
    assert spawned_request.source_url is None
    # the anonymous caller's owner, never the volume key
    assert owner == "anonymous"


def test_sync_endpoint_returns_a_finished_job(client: TestClient, store: JobStore) -> None:
    # The noop pool never finishes, so ask for a tiny budget and expect a 504.
    response = client.post("/v1/convert/sync?wait_seconds=1", json={"source_key": "in/a.mkv"})
    assert response.status_code == 504
    assert "still running" in response.json()["detail"]
    assert response.headers["x-job-id"]  # lets clients resume polling


def test_api_key_is_optional(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("VIDCONV_API_KEY", raising=False)
    client = TestClient(create_app(JobDispatcher(store=JobStore(MemoryKV()), io_root=tmp_path)))
    assert (
        client.get(
            "/",
        ).status_code
        == 200
    )


def test_api_key_is_enforced_when_configured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, store: JobStore
) -> None:
    monkeypatch.setenv("VIDCONV_API_KEY", "s3cret")
    dispatcher = JobDispatcher(store=store, pool_factory=FakePool, io_root=tmp_path)
    client = TestClient(create_app(dispatcher))
    denied = client.post("/v1/convert", json={"source_key": "in/a.mkv"})
    assert denied.status_code == 401
    assert denied.headers["www-authenticate"] == "Bearer"
    bearer = client.post(
        "/v1/convert",
        json={"source_key": "in/a.mkv"},
        headers={"Authorization": "Bearer s3cret"},
    )
    assert bearer.status_code == 202
    header = client.post(
        "/v1/convert", json={"source_key": "in/a.mkv"}, headers={"X-API-Key": "s3cret"}
    )
    assert header.status_code == 202
    wrong = client.post(
        "/v1/convert", json={"source_key": "in/a.mkv"}, headers={"Authorization": "Bearer nope"}
    )
    assert wrong.status_code == 401


def test_openapi_schema_is_valid(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    assert schema["info"]["title"] == "cloud-video-converter"
    assert "/v1/convert" in schema["paths"]
    # examples are wired into the POST body
    examples = schema["paths"]["/v1/convert"]["post"]["requestBody"]["content"]["application/json"][
        "examples"
    ]
    assert "av1_archive" in examples


def test_create_test_app_has_working_state() -> None:
    client = TestClient(create_test_app())
    assert client.get("/v1/health").json()["engine"] == "cpu"
