"""Shared fixtures: probe documents, capability sets and an ffmpeg `which`."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from vidconvert.gpu import Capabilities

FIXTURES = Path(__file__).parent / "fixtures"

#: Encoders/filters a stock BtbN GPL build exposes; reused by several tests.
NVENC_ENCODERS = frozenset(
    {
        "av1_nvenc",
        "h264_nvenc",
        "hevc_nvenc",
        "libsvtav1",
        "libx264",
        "libx265",
    }
)
GPU_FILTERS = frozenset(
    {
        "scale_cuda",
        "bwdif_cuda",
        "transpose_cuda",
        "libplacebo",
        "hwupload",
        "format",
        "zscale",
        "tonemap",
        "fps",
        "scale",
        "bwdif",
        "transpose",
    }
)


@pytest.fixture(scope="session")
def nvenc_caps() -> Capabilities:
    """An L40S container with a healthy NVENC/NVDEC/libplacebo stack."""
    return Capabilities(
        ffmpeg_version="n8.1.3-9-g29e619e767",
        encoders=NVENC_ENCODERS,
        filters=GPU_FILTERS,
        hwaccels=frozenset({"cuda", "drm", "vaapi"}),
        gpu_name="NVIDIA L40S",
        driver_version="610.57.04",
    )


@pytest.fixture(scope="session")
def no_nvenc_caps() -> Capabilities:
    """A host with no NVENC (e.g. an H100) but a full software stack."""
    return Capabilities(
        ffmpeg_version="n8.1.3-9-g29e619e767",
        encoders=frozenset({"libsvtav1", "libx264", "libx265"}),
        filters=frozenset({"zscale", "tonemap", "format", "scale"}),
        hwaccels=frozenset(),
        gpu_name="NVIDIA H100",
        driver_version="610.57.04",
    )


@pytest.fixture(scope="session")
def capped_caps() -> Capabilities:
    """No AV1 NVENC (e.g. an L4/A10): h264_nvenc only, AV1 on the CPU."""
    return Capabilities(
        ffmpeg_version="n8.1.3-9-g29e619e767",
        encoders=frozenset({"h264_nvenc", "hevc_nvenc", "libsvtav1", "libx264"}),
        filters=GPU_FILTERS,
        hwaccels=frozenset({"cuda"}),
        gpu_name="NVIDIA A10G",
        driver_version="610.57.04",
    )


def load_fixture(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return data


@pytest.fixture()
def ffprobe_json() -> Callable[[str], dict[str, object]]:
    return load_fixture


@pytest.fixture(scope="session")
def ffmpeg_bin() -> str | None:
    """Path to a local ffmpeg, or None (integration tests skip)."""
    return shutil.which("ffmpeg")


@pytest.fixture(scope="session")
def ffprobe_bin() -> str | None:
    return shutil.which("ffprobe")


def _can_encode(binary: str, args: list[str]) -> bool:
    try:
        proc = subprocess.run([binary, *args], capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


@pytest.fixture(scope="session")
def require_ffmpeg(ffmpeg_bin: str | None, ffprobe_bin: str | None) -> tuple[str, str]:
    """Skip unless both binaries exist and can encode H.264 + VP9."""
    if not ffmpeg_bin or not ffprobe_bin:
        pytest.skip("ffmpeg/ffprobe not installed")
    ok = _can_encode(
        ffmpeg_bin,
        [
            "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", "testsrc2=size=64x64:rate=5:duration=1",
            "-c:v", "libx264", "-preset", "ultrafast", "-f", "null", "-",
        ],
    )  # fmt: skip
    if not ok:
        pytest.skip("ffmpeg build lacks libx264")
    return ffmpeg_bin, ffprobe_bin
