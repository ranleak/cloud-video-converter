"""Capability detection: parsing, degradation and the NVENC smoke test."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from vidconvert.gpu import (
    Capabilities,
    chosen_tier_tiers,
    detect,
    parse_encoder_list,
    parse_filter_list,
    parse_hwaccels,
    parse_nvenc_session_limit,
    parse_nvidia_smi,
    parse_version_line,
)
from vidconvert.models import Codec

FFMPEG_VERSION = """\
ffmpeg version n8.1.3-9-g29e619e767 Copyright (c) 2000-2026 the FFmpeg developers
built with gcc 14.2.0 (Debian 14.2.0-19)
configuration: --enable-gpl --enable-version3 --enable-cuda-llvm --enable-libsvtav1
  --enable-nvenc --enable-libx264 --extra-version=20260930
"""

FFMPEG_ENCODERS = """\
Encoders:
 V..... = Video
 A..... = Audio
 ------
 V....D av1_nvenc            NVIDIA NVENC av1 encoder (codec av1)
 V....D libsvtav1            SVT-AV1 encoder (codec av1)
 V....D libx264              libx264 H.264 encoder
 V....D h264_nvenc           NVIDIA NVENC H.264 encoder
 V....D hevc_nvenc           NVIDIA NVENC hevc encoder
 A....D aac                  AAC encoder
 A....D libopus              libopus encoder
"""

FFMPEG_FILTERS = """\
Filters:
 T.. = Timeline support
 .. = Dynamic
 .. scale_cuda         V->V       GPU accelerated video resizer
 T. bwdif_cuda         V->V       Deinterlace CUDA frames
 .. transpose_cuda     V->V       Transpose input video using CUDA
 .. libplacebo         N->V       Apply various GPU filters from libplacebo
 .. hwupload           V->V       Upload a normal frame to a hardware frame
 .S tonemap            V->V       Conversion to/from different dynamic ranges
 .S zscale             V->V       Apply resizing, colorspace and bit depth conversion
 .. format             V->V       Convert the input video to any of the formats
"""

NVIDIA_SMI_QUERY = "NVIDIA L40S, 610.57.04\n"
NVIDIA_SMI_Q = """\
==============NVSMI LOG==============

Driver Version                            : 610.57.04
CUDA Version                              : 13.1

Attached GPUs                             : 1
GPU 00000000:01:00.0
    Product Name                          : NVIDIA L40S
    Encoder                               : 3
    Decoder                               : 3
"""


def test_parse_version_line() -> None:
    version, build = parse_version_line(FFMPEG_VERSION)
    assert version.startswith("n8.1.3")
    assert build == "20260930"


def test_parse_encoder_list() -> None:
    encoders = parse_encoder_list(FFMPEG_ENCODERS)
    assert {"av1_nvenc", "libsvtav1", "h264_nvenc", "aac"} <= encoders
    assert "V....." not in encoders


def test_parse_filter_list() -> None:
    filters = parse_filter_list(FFMPEG_FILTERS)
    assert {"scale_cuda", "libplacebo", "tonemap", "zscale", "hwupload"} <= filters


def test_parse_hwaccels() -> None:
    text = "Hardware acceleration methods:\ncuda\nvaapi\ndrm\nvulkan\n"
    assert parse_hwaccels(text) == frozenset({"cuda", "vaapi", "drm", "vulkan"})


def test_parse_nvidia_smi_query_output() -> None:
    name, driver = parse_nvidia_smi(NVIDIA_SMI_QUERY)
    assert name == "NVIDIA L40S"
    assert driver == "610.57.04"


def test_parse_nvidia_smi_table_output() -> None:
    name, driver = parse_nvidia_smi(NVIDIA_SMI_Q)
    assert name == "NVIDIA L40S"
    assert driver == "610.57.04"


def test_datacenter_gpu_has_no_session_limit() -> None:
    assert not parse_nvenc_session_limit(NVIDIA_SMI_Q)


def test_consumer_gpu_reports_session_limit() -> None:
    text = """\
    GPU 00000000:01:00.0
        Product Name                          : NVIDIA GeForce RTX 4090
        Encoder                               : N/A
"""
    assert parse_nvenc_session_limit(text)


def _fake_runner(outputs: dict[str, str], calls: list[list[str]]) -> Callable[[list[str]], str]:
    def run(args: list[str]) -> str:
        calls.append(args)
        joined = " ".join(args)
        for needle, out in outputs.items():
            if needle in joined:
                return out
        return ""

    return run


def test_detect_full_capabilities() -> None:
    calls: list[list[str]] = []
    runner = _fake_runner(
        {
            "-version": FFMPEG_VERSION,
            "-encoders": FFMPEG_ENCODERS,
            "-filters": FFMPEG_FILTERS,
            "-hwaccels": "cuda\nvaapi\n",
            "name,driver_version": NVIDIA_SMI_QUERY,
            "-q": NVIDIA_SMI_Q,
            "h264_nvenc -f null": "",
        },
        calls,
    )
    caps = detect(run=runner)
    assert caps.nvenc and caps.av1_nvenc and caps.svt_av1
    assert caps.zero_copy
    assert caps.hdr_gpu() and caps.hdr_cpu()
    assert caps.gpu_name == "NVIDIA L40S"
    assert caps.can_tier_gpu(Codec.AV1)
    assert caps.can_tier_gpu(Codec.H264)
    assert any("testsrc2" in " ".join(c) for c in calls), "NVENC smoke test did not run"


def test_detect_degrades_when_nvenc_smoke_test_fails() -> None:
    runner = _fake_runner(
        {
            "-version": FFMPEG_VERSION,
            "-encoders": FFMPEG_ENCODERS,
            "-filters": FFMPEG_FILTERS,
            "-hwaccels": "cuda\n",
            "name,driver_version": NVIDIA_SMI_QUERY,
            "-q": NVIDIA_SMI_Q,
            "h264_nvenc -f null": (
                "[h264_nvenc @ 0x1] OpenEncodeSessionEx failed: unsupported device (2)\n"
            ),
        },
        [],
    )
    caps = detect(run=runner)
    assert not caps.nvenc
    assert not caps.zero_copy
    assert "OpenEncodeSessionEx" in caps.nvenc_error
    assert any("no usable NVENC" in note for note in caps.notes)
    # Correct output is still possible through software
    assert chosen_tier_tiers(caps) == {"av1": "software", "h264": "software"}


def test_detect_without_ffmpeg_does_not_raise() -> None:
    def broken(args: list[str]) -> str:
        raise FileNotFoundError("ffmpeg")

    caps = detect(run=broken)
    assert caps.ffmpeg_version == ""
    assert not caps.nvenc
    assert caps.can_tier_gpu(Codec.AV1) is False


def test_capabilities_require_zero_copy_for_gpu_tier() -> None:
    # NVENC encoders present but no scale_cuda/hwaccel: hybrid, not zero-copy.
    caps = Capabilities(
        encoders=frozenset({"av1_nvenc", "h264_nvenc", "libsvtav1"}),
        filters=frozenset({"format"}),
        hwaccels=frozenset(),
    )
    assert caps.nvenc
    assert not caps.zero_copy
    assert not caps.can_tier_gpu(Codec.AV1)
    assert not caps.hdr_gpu()


def test_hdr_needs_libplacebo_and_hwupload() -> None:
    caps = Capabilities(filters=frozenset({"libplacebo"}))
    assert not caps.hdr_gpu()
    caps = Capabilities(filters=frozenset({"libplacebo", "hwupload"}))
    assert caps.hdr_gpu()


def test_summary_is_json_safe(nvenc_caps: Capabilities) -> None:
    import json

    payload = nvenc_caps.summary()
    json.dumps(payload)
    assert payload["nvenc"] is True
    encoders = payload["encoders"]
    assert isinstance(encoders, list)
    assert "av1_nvenc" in encoders


@pytest.mark.parametrize(
    ("encoders", "expected"),
    [
        ({"av1_nvenc", "h264_nvenc", "libsvtav1"}, {"av1": "gpu", "h264": "gpu"}),
        ({"h264_nvenc", "libsvtav1"}, {"av1": "software", "h264": "gpu"}),
        ({"libsvtav1", "libx264"}, {"av1": "software", "h264": "software"}),
        (set(), {"av1": "unavailable", "h264": "unavailable"}),
    ],
)
def test_chosen_tiers(encoders: set[str], expected: dict[str, str]) -> None:
    caps = Capabilities(
        encoders=frozenset(encoders),
        filters=frozenset({"scale_cuda", "format"}) if "h264_nvenc" in encoders else frozenset(),
        hwaccels=frozenset({"cuda"}) if "h264_nvenc" in encoders else frozenset(),
    )
    assert chosen_tier_tiers(caps) == expected
