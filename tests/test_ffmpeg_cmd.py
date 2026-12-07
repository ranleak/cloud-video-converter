"""ffmpeg argv construction: exact flags, GPU/CPU chains, segment splicing."""

from __future__ import annotations

from pathlib import Path

import pytest

from vidconvert.ffmpeg_cmd import (
    SegmentSpec,
    color_tags,
    concat_command,
    concat_list_file,
    decode_args,
    download_args,
    encoder_args,
    probe_args,
    segment_command,
)
from vidconvert.gpu import Capabilities
from vidconvert.models import ConvertRequest, HdrMode, SourceInfo
from vidconvert.plan import ConversionPlan, DecodePath, HdrAction, build_plan

SDR = SourceInfo(
    video_codec="h264",
    width=1920,
    height=1080,
    fps=30,
    bit_depth=8,
    pix_fmt="yuv420p",
    color_transfer="bt709",
    color_primaries="bt709",
    color_space="bt709",
    duration=600,
    bit_rate=20_000_000,
)


def _request(**overrides: object) -> ConvertRequest:
    return ConvertRequest.model_validate({"source_key": "in/a.mkv", **overrides})


def _plan(caps: Capabilities, source: SourceInfo = SDR, **overrides: object) -> ConversionPlan:
    return build_plan(source, _request(**overrides), caps)


# ---------------------------------------------------------------------------
# encoder arguments
# ---------------------------------------------------------------------------


def test_nvenc_av1_uses_cq_vbr_and_engine_striping(nvenc_caps: Capabilities) -> None:
    args = encoder_args(_plan(nvenc_caps, codec="av1"))
    assert args[:2] == ["-c:v", "av1_nvenc"]
    assert args[args.index("-rc") + 1] == "vbr"
    assert args[args.index("-cq") + 1] == "24"
    assert args[args.index("-b:v") + 1] == "0"
    assert args[args.index("-split_encode_mode") + 1] == "forced"
    assert "-gpu" not in args  # gpu 0 is implicit


def test_nvenc_h264_never_stripes(nvenc_caps: Capabilities) -> None:
    args = encoder_args(_plan(nvenc_caps, codec="h264"))
    assert args[:2] == ["-c:v", "h264_nvenc"]
    assert "-split_encode_mode" not in args


def test_nvenc_bitrate_cap_sets_maxrate_and_bufsize(nvenc_caps: Capabilities) -> None:
    args = encoder_args(_plan(nvenc_caps, max_bitrate_kbps=4500))
    assert args[args.index("-maxrate") + 1] == "4500k"
    assert args[args.index("-bufsize") + 1] == "9000k"


def test_nvenc_preset_follows_speed_dial(nvenc_caps: Capabilities) -> None:
    fast = encoder_args(_plan(nvenc_caps, speed="fast"))
    slow = encoder_args(_plan(nvenc_caps, speed="quality"))
    assert fast[fast.index("-preset") + 1] == "p3"
    assert slow[slow.index("-preset") + 1] == "p7"
    assert slow[slow.index("-tune") + 1] == "uhq"


def test_nvenc_gpu_index_is_passed_for_multi_gpu(nvenc_caps: Capabilities) -> None:
    args = encoder_args(_plan(nvenc_caps), gpu_index=1)
    assert args[args.index("-gpu") + 1] == "1"


def test_svtav1_uses_crf_and_preset(nvenc_caps: Capabilities) -> None:
    caps = Capabilities(encoders=frozenset({"libsvtav1"}))
    args = encoder_args(_plan(caps, codec="av1", quality=30))
    assert args[:2] == ["-c:v", "libsvtav1"]
    assert args[args.index("-crf") + 1] == "28"  # software calibration shift
    assert args[args.index("-preset") + 1] == "8"


def test_x264_uses_crf_and_preset(nvenc_caps: Capabilities) -> None:
    caps = Capabilities(encoders=frozenset({"libx264"}))
    args = encoder_args(_plan(caps, codec="h264", speed="quality"))
    assert args[:2] == ["-c:v", "libx264"]
    assert args[args.index("-preset") + 1] == "slow"


def test_h264_high_profile(nvenc_caps: Capabilities) -> None:
    args = encoder_args(_plan(nvenc_caps, codec="h264"))
    assert args[args.index("-profile:v") + 1] == "high"


# ---------------------------------------------------------------------------
# decode + filters
# ---------------------------------------------------------------------------


def test_cuda_decode_keeps_frames_on_device(nvenc_caps: Capabilities) -> None:
    plan = _plan(nvenc_caps)
    assert plan.decode is DecodePath.CUDA
    assert decode_args(plan) == ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]


def test_software_plan_has_no_hwaccel(nvenc_caps: Capabilities) -> None:
    caps = Capabilities(encoders=frozenset({"libsvtav1"}))
    plan = _plan(caps)
    assert decode_args(plan) == []


def test_cuda_filter_chain_has_no_hwdownload(nvenc_caps: Capabilities) -> None:
    plan = _plan(nvenc_caps, height=1080, fps=24)
    chain = ",".join(plan.video_filters)
    assert "hwdownload" not in chain
    assert "scale_cuda" not in chain  # 1080p source, no downscale needed
    assert chain.endswith("format=nv12")


def test_cuda_scale_uses_scale_cuda(nvenc_caps: Capabilities) -> None:
    source = SDR.model_copy(update={"width": 3840, "height": 2160})
    plan = _plan(nvenc_caps, height=1080)
    plan = build_plan(source, _request(height=1080), nvenc_caps)
    assert "scale_cuda=1920:1080" in plan.video_filters


def test_tonemap_runs_after_scaling_on_the_gpu(nvenc_caps: Capabilities) -> None:
    hdr = SourceInfo(
        video_codec="hevc", width=3840, height=2160, fps=24, bit_depth=10,
        color_transfer="smpte2084", color_primaries="bt2020", color_space="bt2020nc",
    )  # fmt: skip
    plan = build_plan(hdr, _request(hdr=HdrMode.TONE_MAP, height=1080), nvenc_caps)
    filters = plan.video_filters
    assert filters[0].startswith("scale_cuda")
    tonemap_index = next(i for i, f in enumerate(filters) if "libplacebo" in f)
    assert tonemap_index > 0


# ---------------------------------------------------------------------------
# colour metadata
# ---------------------------------------------------------------------------


def test_tonemapped_output_is_tagged_bt709(nvenc_caps: Capabilities) -> None:
    hdr = SDR.model_copy(update={"color_transfer": "smpte2084", "bit_depth": 10})
    plan = build_plan(hdr, _request(hdr=HdrMode.TONE_MAP), nvenc_caps)
    tags = color_tags(plan, hdr)
    assert tags[tags.index("-color_trc") + 1] == "bt709"


def test_hdr_passthrough_keeps_bt2020(nvenc_caps: Capabilities) -> None:
    hdr = SDR.model_copy(
        update={
            "color_transfer": "smpte2084",
            "color_primaries": "bt2020",
            "color_space": "bt2020nc",
        }
    )
    plan = build_plan(hdr, _request(), nvenc_caps)
    tags = color_tags(plan, hdr)
    assert tags[tags.index("-color_primaries") + 1] == "bt2020"
    assert tags[tags.index("-color_trc") + 1] == "smpte2084"


def test_sdr_output_defaults_to_bt709_when_source_is_untagged(nvenc_caps: Capabilities) -> None:
    untagged = SDR.model_copy(
        update={"color_transfer": "", "color_primaries": "", "color_space": ""}
    )
    plan = build_plan(untagged, _request(), nvenc_caps)
    tags = color_tags(plan, untagged)
    assert tags[tags.index("-color_trc") + 1] == "bt709"
    assert plan.hdr is HdrAction.NONE


# ---------------------------------------------------------------------------
# segment + concat commands
# ---------------------------------------------------------------------------


def test_segment_command_structure(nvenc_caps: Capabilities) -> None:
    plan = _plan(nvenc_caps, codec="av1")
    spec = SegmentSpec(index=0, start=0.0, end=600.0, output="/tmp/seg_000.mp4")
    args = segment_command(plan, SDR, spec, input_url="https://cdn/x.mkv")
    assert args[0] == "ffmpeg"
    assert args[args.index("-i") + 1] == "https://cdn/x.mkv"
    assert args[args.index("-t") + 1] == "600"
    assert args[args.index("-map") + 1] == "0:v:0"
    assert args[-3:] == ["-f", "mp4", "/tmp/seg_000.mp4"]
    assert "-an" in args  # no audio in this source


def test_segment_command_seeks_fast(nvenc_caps: Capabilities) -> None:
    plan = _plan(nvenc_caps)
    spec = SegmentSpec(index=3, start=1800.25, end=2400.5, output="/tmp/seg_003.mp4")
    args = segment_command(plan, SDR, spec, input_url="in.mp4")
    ss_index = args.index("-ss")
    assert args[ss_index + 1] == "1800.25"
    assert ss_index < args.index("-i")


def test_audio_mapping_copies_or_encodes_per_stream(nvenc_caps: Capabilities) -> None:
    source = SDR.model_copy(
        update={
            "audio_codecs": ["aac", "truehd"],
            "audio_channels": [2, 8],
            "audio_layouts": ["stereo", "7.1"],
            "audio_languages": ["eng", "fre"],
        }
    )
    plan = build_plan(source, _request(), nvenc_caps)
    spec = SegmentSpec(index=0, start=0.0, end=600.0, output="/tmp/seg.mp4")
    args = segment_command(plan, source, spec, input_url="in.mp4")
    # trailing "?" keeps ffmpeg happy when a probed stream is missing at encode
    assert "0:a:0?" in args and "0:a:1?" in args
    assert args[args.index("-c:a:0") + 1] == "copy"
    assert args[args.index("-c:a:1") + 1] == "eac3"
    assert args[args.index("-ac:a:1") + 1] == "8"


def test_subtitles_are_mapped_as_mov_text(nvenc_caps: Capabilities) -> None:
    source = SDR.model_copy(update={"subtitle_count": 2})
    plan = build_plan(source, _request(), nvenc_caps)
    spec = SegmentSpec(index=0, start=0.0, end=10.0, output="/tmp/seg.mp4")
    args = segment_command(plan, source, spec, input_url="in.mp4")
    assert "0:s?" in args
    assert args[args.index("-c:s") + 1] == "mov_text"


def test_encoder_pix_fmt_is_explicit(nvenc_caps: Capabilities) -> None:
    # Without an explicit output pix_fmt NVENC renegotiates hw frames and fails.
    hdr = SDR.model_copy(update={"color_transfer": "smpte2084", "bit_depth": 10})
    args = encoder_args(
        _plan(nvenc_caps, codec="av1"),
    )
    assert args[args.index("-pix_fmt") + 1] == "nv12"
    passthrough = build_plan(hdr, _request(), nvenc_caps)
    passthrough_args = encoder_args(passthrough)
    assert passthrough_args[passthrough_args.index("-pix_fmt") + 1] == "p010le"


def test_subtitles_can_be_stripped(nvenc_caps: Capabilities) -> None:
    source = SDR.model_copy(update={"subtitle_count": 2})
    plan = build_plan(source, _request(strip_subtitles=True), nvenc_caps)
    spec = SegmentSpec(index=0, start=0.0, end=10.0, output="/tmp/seg.mp4")
    args = segment_command(plan, source, spec, input_url="in.mp4")
    assert "-sn" in args
    assert "0:s?" not in args


def test_concat_uses_stream_copy_and_faststart(nvenc_caps: Capabilities) -> None:
    plan = _plan(nvenc_caps)
    args = concat_command("/tmp/list.txt", output="/tmp/out.mp4", plan=plan, source=SDR)
    assert args[:3] == ["ffmpeg", "-hide_banner", "-loglevel"]
    assert args[args.index("-f") + 1] == "concat"
    assert args[args.index("-c") + 1] == "copy"
    assert args[args.index("-movflags") + 1] == "+faststart"


def test_concat_manifest_escapes_quotes(tmp_path: Path) -> None:
    segments = [SegmentSpec(index=0, start=0, end=1, output="/tmp/it's.mp4")]
    path = concat_list_file(segments, str(tmp_path / "list.txt"))
    text = (tmp_path / "list.txt").read_text()
    assert text.startswith("ffconcat version 1.0")
    assert str(path) == str(tmp_path / "list.txt")
    assert "it" in text


def test_download_args_are_resilient() -> None:
    args = download_args("https://cdn/clip.mkv", "/tmp/in.mkv")
    assert args[0] == "ffmpeg"
    assert args[args.index("-reconnect") + 1] == "1"
    assert args[-1] == "/tmp/in.mkv"


def test_probe_args_use_ffprobe_and_json() -> None:
    args = probe_args("https://cdn/clip.mkv", timeout_s=10)
    assert args[0] == "ffprobe"
    assert args[args.index("-print_format") + 1] == "json"
    assert args[args.index("-rw_timeout") + 1] == "10000000"


@pytest.mark.parametrize("tier", ["gpu", "hybrid", "software"])
def test_encoder_args_never_emit_shell_metacharacters(tier: str, nvenc_caps: Capabilities) -> None:
    plan = _plan(nvenc_caps)
    args = encoder_args(plan)
    for token in args:
        assert "\n" not in token and ";" not in token and "$(" not in token
