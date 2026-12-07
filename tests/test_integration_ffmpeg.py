"""End-to-end runs against a real ffmpeg build.

These use the software tier (``libx264`` / ``libsvtav1``) because CI has no GPU,
but they exercise *the same engine* the GPU container runs: probe -> plan ->
segments -> concat -> publish, with real files. Skipped when ffmpeg is absent or
lacks libx264.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import pytest

from vidconvert.engine import JobEngine
from vidconvert.gpu import Capabilities
from vidconvert.models import (
    AudioMode,
    ChannelLayout,
    Codec,
    ConvertRequest,
    JobResult,
    Speed,
)
from vidconvert.storage import JobStore, MemoryKV

pytestmark = [pytest.mark.integration, pytest.mark.slow]


SOFTWARE = Capabilities(
    encoders=frozenset({"libsvtav1", "libx264", "aac"}),
    filters=frozenset({"zscale", "tonemap", "format", "scale", "fps", "bwdif"}),
)


def _make_source(ffmpeg: str, path: Path, *, audio_channels: int = 2, duration: int = 6) -> None:
    layout = "5.1|FL=c0|FR=c0|FC=c0|LFE=c0|BL=c0|BR=c0" if audio_channels == 6 else "stereo|c0=c0"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=640x360:rate=30:duration={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-filter_complex",
            f"[1:a]pan={layout}[a]",
            "-map",
            "0:v",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(path),
        ],
        check=True,
        timeout=180,
    )


def _probe(
    ffprobe: str,
    path: Path,
    *entries: str,
    kind: str = "video",
    container: bool = False,
) -> dict[str, str]:
    """Read a few ffprobe fields: video/audio stream or container-level."""
    selector: list[str] = [] if container else ["-select_streams", f"{kind[0]}:0"]
    scope = "format" if container else "stream"
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            *selector,
            "-show_entries",
            f"{scope}={','.join(entries)}",
            "-of",
            "default=noprint_wrappers=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    out: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            out[key] = value
    return out


@pytest.fixture()
def tools(require_ffmpeg: tuple[str, str]) -> tuple[str, str]:
    return require_ffmpeg


@pytest.fixture()
def workspace(require_ffmpeg: tuple[str, str], tmp_path: Path) -> Path:
    ffmpeg, _ = require_ffmpeg
    io = tmp_path / "io"
    (io / "in").mkdir(parents=True)
    _make_source(ffmpeg, io / "in" / "clip.mp4")
    return io


def _run(workspace: Path, *requests: ConvertRequest) -> list[JobResult]:
    async def go() -> list[JobResult]:
        store = JobStore(MemoryKV())
        engine = JobEngine(SOFTWARE, store, io_root=workspace, work_root=workspace / "work")
        results: list[JobResult] = []
        for index, request in enumerate(requests):
            results.append(
                await engine.run(
                    request,
                    job_id=f"it{index}",
                    output_path=workspace / "out" / f"it{index}.mp4",
                )
            )
        return results

    return asyncio.run(go())


def test_h264_to_h264_end_to_end(workspace: Path, tools: tuple[str, str]) -> None:
    _, ffprobe = tools
    (result,) = _run(
        workspace,
        ConvertRequest(source_key="in/clip.mp4", codec=Codec.H264, quality=30, speed=Speed.FAST),
    )
    output = workspace / "out" / "it0.mp4"
    assert result.status == "succeeded"
    assert output.exists() and output.stat().st_size > 1000
    info = _probe(ffprobe, output, "codec_name", "width", "height", "pix_fmt")
    assert info["codec_name"] == "h264"
    assert (info["width"], info["height"]) == ("640", "360")
    assert info["pix_fmt"] == "yuv420p"


def test_h264_to_av1_end_to_end(workspace: Path, tools: tuple[str, str]) -> None:
    ffmpeg, ffprobe = tools
    if (
        "libsvtav1"
        not in subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True
        ).stdout
    ):
        pytest.skip("this ffmpeg has no libsvtav1")
    (result,) = _run(
        workspace,
        ConvertRequest(source_key="in/clip.mp4", codec=Codec.AV1, quality=35, speed=Speed.FAST),
    )
    assert result.codec == "av1"
    info = _probe(ffprobe, workspace / "out" / "it0.mp4", "codec_name")
    assert info["codec_name"] == "av1"


def test_downscale_and_audio_transcode(workspace: Path, tools: tuple[str, str]) -> None:
    _, ffprobe = tools
    (result,) = _run(
        workspace,
        ConvertRequest(
            source_key="in/clip.mp4",
            codec=Codec.H264,
            height=240,
            audio=AudioMode.EAC3,
            audio_bitrate_kbps=384,
            channels=ChannelLayout.STEREO,
            quality=32,
            speed=Speed.FAST,
        ),
    )
    assert result.scaled
    output = workspace / "out" / "it0.mp4"
    video = _probe(ffprobe, output, "height")
    assert video["height"] == "240"
    audio = _probe(ffprobe, output, "codec_name", "channels", kind="audio")
    assert audio["codec_name"] == "eac3"
    assert audio["channels"] == "2"


def test_multi_segment_job_concats_cleanly(
    workspace: Path, tools: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two independently encoded halves must join into one playable file."""
    ffmpeg, ffprobe = tools
    _make_source(ffmpeg, workspace / "in" / "long.mp4", duration=8)
    # A deployment reaches this path with 2+ GPUs and a long input; force the
    # same cuts here so the concat machinery runs on a CPU-only box.
    monkeypatch.setattr(
        "vidconvert.engine.segment_specs",
        lambda *_args: [(0.0, 4.0), (4.0, 8.0)],
    )

    async def go() -> JobResult:
        engine = JobEngine(
            SOFTWARE, JobStore(MemoryKV()), io_root=workspace, work_root=workspace / "work"
        )
        return await engine.run(
            ConvertRequest(source_key="in/long.mp4", codec=Codec.H264, speed=Speed.FAST),
            job_id="itseg",
            output_path=workspace / "out" / "itseg.mp4",
        )

    result = asyncio.run(go())
    assert result.status == "succeeded"
    output = workspace / "out" / "itseg.mp4"
    duration = float(_probe(ffprobe, output, "duration", container=True)["duration"])
    assert 7.5 <= duration <= 8.5
    # both segments made it: each half is a full keyframe-interval of the source
    assert output.stat().st_size > 5000
    video = _probe(ffprobe, output, "codec_name", "nb_frames")
    assert video["codec_name"] == "h264"


def test_vp9_webm_input(workspace: Path, tools: tuple[str, str]) -> None:
    ffmpeg, ffprobe = tools
    clip = workspace / "in" / "clip.webm"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=25:duration=3",
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "1M",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
            str(clip),
        ],
        check=True,
        timeout=180,
    )
    (result,) = _run(
        workspace, ConvertRequest(source_key="in/clip.webm", codec=Codec.H264, speed=Speed.FAST)
    )
    assert result.status == "succeeded"
    assert result.duration_seconds == pytest.approx(3.0, abs=0.2)


def test_unreadable_input_fails_with_a_useful_error(workspace: Path) -> None:
    (workspace / "in" / "junk.mkv").write_bytes(b"this is not a video" * 100)
    with pytest.raises(Exception, match="could not read the input"):
        _run(workspace, ConvertRequest(source_key="in/junk.mkv"))


def test_missing_key_fails(workspace: Path) -> None:
    with pytest.raises(Exception, match="not found on the volume"):
        _run(workspace, ConvertRequest(source_key="in/absent.mp4"))
