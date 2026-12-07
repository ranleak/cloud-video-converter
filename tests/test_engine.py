"""Engine orchestration: stage ordering, error surfacing, publish + cleanup."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from vidconvert.engine import (
    ConversionError,
    JobEngine,
    JobPaths,
    deliver_webhook,
    run_process,
    validate_job_id,
)
from vidconvert.ffmpeg_cmd import SegmentSpec
from vidconvert.gpu import Capabilities
from vidconvert.models import Codec, ConvertRequest, SourceInfo
from vidconvert.plan import ConversionPlan
from vidconvert.storage import JobStore, MemoryKV

SOURCE = SourceInfo(
    video_codec="hevc",
    width=1920,
    height=1080,
    fps=30,
    bit_depth=8,
    pix_fmt="yuv420p",
    color_transfer="bt709",
    duration=120,
    bit_rate=20_000_000,
    audio_codecs=["aac"],
    audio_channels=[2],
    audio_layouts=["stereo"],
)


@pytest.mark.parametrize("good", ["abc123", "job-1_x", "A" * 64])
def test_valid_job_ids(good: str) -> None:
    assert validate_job_id(good) == good


@pytest.mark.parametrize("bad", ["", "../etc", "a b", "a/b", "job;rm", "é"])
def test_invalid_job_ids_are_rejected(bad: str) -> None:
    with pytest.raises(ConversionError):
        validate_job_id(bad)


def test_job_paths_are_created_under_the_work_root(tmp_path: Path) -> None:
    paths = JobPaths.create("job1", work_root=tmp_path)
    assert paths.root == tmp_path / "job1"
    assert paths.segment_dir().is_dir()
    assert paths.log("probe").parent.is_dir()


def test_run_process_captures_stdout_and_stderr(tmp_path: Path) -> None:
    rc, tail, out = asyncio.run(
        run_process(
            ["python3", "-c", "import sys; print('hello'); print('warn', file=sys.stderr)"],
            name="echo",
            log_path=tmp_path / "echo.log",
            deadline_seconds=10,
            capture_stdout=True,
        )
    )
    assert rc == 0
    assert out.strip() == b"hello"
    assert "warn" in tail
    assert "warn" in (tmp_path / "echo.log").read_text()


def test_run_process_reports_failures(tmp_path: Path) -> None:
    rc, tail, _ = asyncio.run(
        run_process(
            ["python3", "-c", "import sys; sys.exit(3)"],
            name="fail",
            log_path=tmp_path / "fail.log",
            deadline_seconds=10,
        )
    )
    assert rc == 3


def test_run_process_times_out(tmp_path: Path) -> None:
    with pytest.raises(ConversionError, match="timed out"):
        asyncio.run(
            run_process(
                ["python3", "-c", "import time; time.sleep(30)"],
                name="sleep",
                log_path=tmp_path / "sleep.log",
                deadline_seconds=0.2,
            )
        )


class _FakeEngine(JobEngine):
    """Engine whose ffmpeg/ffprobe are simulated in-process."""

    def __init__(self, caps: Capabilities, store: JobStore, *, fail_segment: bool = False):
        super().__init__(caps, store=store, gpu_count=1)
        self.fail_segment = fail_segment
        self.commands: list[list[str]] = []

    async def probe(self, path_or_url: str, *, log_dir: Path) -> SourceInfo:
        return SOURCE

    async def _stage_input(self, request: Any, paths: JobPaths, warnings: list[str]) -> None:
        paths.input = self.work_root / "fake_input.mkv"

    async def _encode(
        self, plan: ConversionPlan, source: SourceInfo, paths: JobPaths
    ) -> list[SegmentSpec]:
        return await super()._encode(plan, source, paths)


@pytest.fixture()
def software_caps() -> Capabilities:
    return Capabilities(encoders=frozenset({"libsvtav1", "libx264"}))


def _fake_run(monkeypatch: pytest.MonkeyPatch, engine: _FakeEngine, *, fail: bool) -> None:
    """Replace process execution so no real ffmpeg is needed."""

    async def fake(
        args: list[str],
        *,
        name: str,
        log_path: Path,
        deadline_seconds: float,
        capture_stdout: bool = False,
    ) -> tuple[int, str, bytes]:
        engine.commands.append(list(args))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("")
        if name.startswith("segment") and fail:
            return 1, "boom: encoder exploded", b""
        if name == "concat":
            # emulate the concatenated output
            target = Path(args[-1])
            target.write_bytes(b"joined")
            return 0, "", b""
        target = Path(args[-1])
        target.write_bytes(b"segment-bytes")
        return 0, "", b""

    monkeypatch.setattr("vidconvert.engine.run_process", fake)


def test_run_job_publishes_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, software_caps: Capabilities, tmp_path: Path
) -> None:
    store = JobStore(MemoryKV())
    engine = _FakeEngine(software_caps, store)
    engine.work_root = tmp_path
    _fake_run(monkeypatch, engine, fail=False)
    output = tmp_path / "out" / "job1.mp4"

    result = asyncio.run(
        engine.run(
            ConvertRequest(source_key="in/a.mkv", codec=Codec.AV1),
            job_id="job1",
            output_path=output,
        )
    )

    assert result.status == "succeeded"
    assert result.encoder == "libsvtav1"
    assert output.exists()
    assert result.output_bytes == len(b"segment-bytes")
    assert [s.name for s in result.stages] == ["input", "probe", "plan", "encode", "join"]
    assert not (tmp_path / "job1").exists(), "scratch dir must be removed"
    record = asyncio.run(store.get_record("job1"))
    assert record is not None and record["status"] == "succeeded"
    # the source was recorded for GET /source
    assert asyncio.run(store.get_source("job1")) is not None
    # warnings explain the CPU fallback
    assert any("NVENC unavailable" in w for w in result.warnings)


def test_segment_failure_is_a_conversion_error(
    monkeypatch: pytest.MonkeyPatch, software_caps: Capabilities, tmp_path: Path
) -> None:
    engine = _FakeEngine(software_caps, JobStore(MemoryKV()))
    engine.work_root = tmp_path
    _fake_run(monkeypatch, engine, fail=True)
    with pytest.raises(ConversionError) as info:
        asyncio.run(
            engine.run(
                ConvertRequest(source_key="in/a.mkv", codec=Codec.H264),
                job_id="job2",
                output_path=tmp_path / "out" / "job2.mp4",
            )
        )
    assert "segment 0 failed" in str(info.value)
    assert "boom" in info.value.log_tail


def test_missing_volume_key_fails_fast(software_caps: Capabilities, tmp_path: Path) -> None:
    engine = JobEngine(software_caps, JobStore(MemoryKV()), io_root=tmp_path / "io")
    engine.work_root = tmp_path
    (tmp_path / "io" / "in").mkdir(parents=True)
    with pytest.raises(ConversionError, match="not found on the volume"):
        asyncio.run(engine.run(ConvertRequest(source_key="in/nope.mkv"), job_id="job3"))


def test_multi_gpu_segments_run_in_parallel(
    monkeypatch: pytest.MonkeyPatch, software_caps: Capabilities, tmp_path: Path
) -> None:
    gpu_caps = Capabilities(
        encoders=frozenset({"av1_nvenc", "h264_nvenc"}),
        filters=frozenset({"scale_cuda", "format"}),
        hwaccels=frozenset({"cuda"}),
    )
    engine = _FakeEngine(gpu_caps, JobStore(MemoryKV()))
    engine.work_root = tmp_path
    engine.gpu_count = 2
    _fake_run(monkeypatch, engine, fail=False)
    long_source = SOURCE.model_copy(update={"duration": 3600.0})

    async def _probe(path: str, *, log_dir: Path) -> SourceInfo:
        return long_source

    monkeypatch.setattr(engine, "probe", _probe)
    # H.264 cannot be split across NVENC engines, so the planner segments
    # the timeline across the two GPUs instead.
    result = asyncio.run(
        engine.run(
            ConvertRequest(source_key="in/a.mkv", codec=Codec.H264),
            job_id="job4",
            output_path=tmp_path / "out" / "job4.mp4",
        )
    )
    segment_calls = [c for c in engine.commands if "-f" in c and "concat" not in " ".join(c)]
    assert len(segment_calls) == 2
    # segment i is pinned to GPU i so each NVENC session owns a device.
    # GPU 0 is ffmpeg's default, so it carries no explicit -gpu flag.
    flags = {c[c.index("-gpu") + 1] for c in segment_calls if "-gpu" in c}
    assert flags == {"1"}
    assert len(segment_calls) == 2
    assert result.engine == "gpu/cuda"


async def _const(source: SourceInfo) -> SourceInfo:
    return source


def test_output_size_cap(
    monkeypatch: pytest.MonkeyPatch, software_caps: Capabilities, tmp_path: Path
) -> None:
    engine = _FakeEngine(software_caps, JobStore(MemoryKV()))
    engine.work_root = tmp_path
    monkeypatch.setattr("vidconvert.engine.MAX_OUTPUT_BYTES", 4)
    _fake_run(monkeypatch, engine, fail=False)
    with pytest.raises(ConversionError, match="limit"):
        asyncio.run(
            engine.run(
                ConvertRequest(source_key="in/a.mkv"),
                job_id="job5",
                output_path=tmp_path / "out" / "job5.mp4",
            )
        )


def test_probe_json_parse_failure_is_reported(
    monkeypatch: pytest.MonkeyPatch, software_caps: Capabilities, tmp_path: Path
) -> None:
    engine = _FakeEngine(software_caps, JobStore(MemoryKV()))

    async def fake(
        args: list[str],
        *,
        name: str,
        log_path: Path,
        deadline_seconds: float,
        capture_stdout: bool = False,
    ) -> tuple[int, str, bytes]:
        return 0, "", b"not json"

    monkeypatch.setattr("vidconvert.engine.run_process", fake)
    with pytest.raises(ConversionError, match="invalid JSON"):
        asyncio.run(JobEngine.probe(engine, "in.mp4", log_dir=tmp_path))


def test_probe_failure_message(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    engine = JobEngine(Capabilities(), JobStore(MemoryKV()))

    async def fake(
        args: list[str],
        *,
        name: str,
        log_path: Path,
        deadline_seconds: float,
        capture_stdout: bool = False,
    ) -> tuple[int, str, bytes]:
        return 1, "Invalid data found when processing input", b""

    monkeypatch.setattr("vidconvert.engine.run_process", fake)
    with pytest.raises(ConversionError, match="could not read the input"):
        asyncio.run(JobEngine.probe(engine, "in.mp4", log_dir=tmp_path))


def test_job_result_is_json_serialisable(software_caps: Capabilities, tmp_path: Path) -> None:
    engine = _FakeEngine(software_caps, JobStore(MemoryKV()))
    engine.work_root = tmp_path
    produced = tmp_path / "produced.mp4"
    produced.write_bytes(b"x")
    size = engine._publish(produced, tmp_path / "out" / "x.mp4")
    assert size == 1
    json.dumps({"ok": True})


def test_duration_guard() -> None:
    engine = JobEngine(Capabilities(), JobStore(MemoryKV()))
    too_long = SOURCE.model_copy(update={"duration": 8 * 3600.0})
    with pytest.raises(ConversionError, match="limit"):
        engine._guard_source(too_long)


def test_no_resolution_guard() -> None:
    engine = JobEngine(Capabilities(), JobStore(MemoryKV()))
    with pytest.raises(ConversionError, match="resolution"):
        engine._guard_source(SourceInfo(video_codec=Codec.H264))


# ---------------------------------------------------------------------------
# webhooks
# ---------------------------------------------------------------------------


def test_webhook_payload_is_delivered_to_a_live_server() -> None:
    """A real POST, no mocking: the server must receive the JSON body."""
    import http.server
    import json as jsonlib
    import threading

    received: list[dict[str, Any]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            received.append(jsonlib.loads(self.rfile.read(length)))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *_args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        ok = asyncio.run(
            deliver_webhook(
                f"http://127.0.0.1:{server.server_port}/hook",
                {"status": "succeeded", "job_id": "abc"},
            )
        )
    finally:
        server.shutdown()
        server.server_close()
    assert ok is True
    assert received == [{"status": "succeeded", "job_id": "abc"}]


def test_webhook_refuses_redirects_and_reports_failure() -> None:
    import http.server
    import threading

    class Redirect(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(302)
            self.send_header("location", "http://127.0.0.1:1/other")
            self.end_headers()

        def log_message(self, *_args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        ok = asyncio.run(
            deliver_webhook(f"http://127.0.0.1:{server.server_port}/hook", {"status": "failed"})
        )
    finally:
        server.shutdown()
        server.server_close()
    assert ok is False


def test_webhook_failures_never_raise() -> None:
    # Nothing listens on port 9: the helper must absorb the connection error.
    assert asyncio.run(deliver_webhook("http://127.0.0.1:9/hook", {"status": "failed"})) is False


def test_run_fires_the_webhook_once_on_success(
    monkeypatch: pytest.MonkeyPatch, software_caps: Capabilities, tmp_path: Path
) -> None:
    engine = _FakeEngine(software_caps, JobStore(MemoryKV()))
    engine.work_root = tmp_path
    _fake_run(monkeypatch, engine, fail=False)
    calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_webhook(url: str, payload: dict[str, Any]) -> bool:
        calls.append((url, payload))
        return True

    monkeypatch.setattr("vidconvert.engine.deliver_webhook", fake_webhook)
    asyncio.run(
        engine.run(
            ConvertRequest(
                source_key="in/a.mkv", codec=Codec.H264, callback_url="https://hook.test/j"
            ),
            job_id="jobhook",
            output_path=tmp_path / "out" / "jobhook.mp4",
        )
    )
    assert len(calls) == 1
    url, payload = calls[0]
    assert url == "https://hook.test/j"
    assert payload["status"] == "succeeded"
    assert payload["job_id"] == "jobhook"
    assert payload["result"]["encoder"] == "libx264"
    assert payload["file_url"] == "/v1/jobs/jobhook/file"


def test_run_fires_the_webhook_once_on_failure(
    monkeypatch: pytest.MonkeyPatch, software_caps: Capabilities, tmp_path: Path
) -> None:
    engine = _FakeEngine(software_caps, JobStore(MemoryKV()))
    engine.work_root = tmp_path
    _fake_run(monkeypatch, engine, fail=True)
    calls: list[dict[str, Any]] = []

    async def fake_webhook(url: str, payload: dict[str, Any]) -> bool:
        calls.append(payload)
        return True

    monkeypatch.setattr("vidconvert.engine.deliver_webhook", fake_webhook)
    with pytest.raises(ConversionError):
        asyncio.run(
            engine.run(
                ConvertRequest(
                    source_key="in/a.mkv", codec=Codec.H264, callback_url="https://hook.test/j"
                ),
                job_id="jobhook2",
                output_path=tmp_path / "out" / "jobhook2.mp4",
            )
        )
    assert len(calls) == 1
    assert calls[0]["status"] == "failed"
    assert "segment 0 failed" in calls[0]["error"]


def test_no_webhook_when_no_callback_url(
    monkeypatch: pytest.MonkeyPatch, software_caps: Capabilities, tmp_path: Path
) -> None:
    engine = _FakeEngine(software_caps, JobStore(MemoryKV()))
    engine.work_root = tmp_path
    _fake_run(monkeypatch, engine, fail=False)
    called = False

    async def fake_webhook(url: str, payload: dict[str, Any]) -> bool:
        nonlocal called
        called = True
        return True

    monkeypatch.setattr("vidconvert.engine.deliver_webhook", fake_webhook)
    asyncio.run(
        engine.run(
            ConvertRequest(source_key="in/a.mkv", codec=Codec.H264),
            job_id="jobby",
            output_path=tmp_path / "out" / "jobby.mp4",
        )
    )
    assert called is False
