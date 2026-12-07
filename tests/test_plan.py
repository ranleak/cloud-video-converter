"""Planner behaviour: codec support, HDR/DV policy, audio, geometry, segments."""

from __future__ import annotations

import itertools

import pytest

from vidconvert.catalog import Tier
from vidconvert.gpu import Capabilities
from vidconvert.models import (
    ConvertRequest,
    Rotation,
    SourceInfo,
    Speed,
)
from vidconvert.plan import (
    DecodePath,
    HdrAction,
    build_plan,
    compute_scale,
    effective_fps,
    normalize_rotation,
    plan_audio,
    plan_segments,
    resolve_hdr,
)


def source(**overrides: object) -> SourceInfo:
    base: dict[str, object] = {
        "video_codec": "hevc",
        "width": 3840,
        "height": 2160,
        "fps": 23.976,
        "bit_depth": 10,
        "pix_fmt": "yuv420p10le",
        "duration": 5400.0,
        "bit_rate": 80_000_000,
        "color_transfer": "smpte2084",
        "color_primaries": "bt2020",
        "color_space": "bt2020nc",
        "color_range": "tv",
        "audio_codecs": ["truehd", "ac3"],
        "audio_channels": [8, 6],
        "audio_layouts": ["7.1", "5.1(side)"],
        "audio_languages": ["eng", "fre"],
        "audio_is_spatial": True,
        "audio_is_atmos": True,
        "subtitle_count": 3,
    }
    base.update(overrides)
    return SourceInfo.model_validate(base)


def request(**overrides: object) -> ConvertRequest:
    return ConvertRequest.model_validate({"source_key": "in/movie.mkv", **overrides})


# ---------------------------------------------------------------------------
# codec / tier selection
# ---------------------------------------------------------------------------


def test_av1_on_a_l40s_uses_nvenc_av1(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(), request(codec="av1"), nvenc_caps)
    assert plan.tier is Tier.GPU
    assert plan.encoder.name == "av1_nvenc"
    assert plan.decode is DecodePath.CUDA


def test_h264_on_a_l40s_uses_nvenc_h264(nvenc_caps: Capabilities) -> None:
    plan = build_plan(
        source(color_transfer="bt709", bit_depth=8), request(codec="h264"), nvenc_caps
    )
    assert plan.tier is Tier.GPU
    assert plan.encoder.name == "h264_nvenc"
    assert plan.profile.profile == "high"


def test_av1_falls_back_to_svtav1_without_nvenc(no_nvenc_caps: Capabilities) -> None:
    plan = build_plan(
        source(color_transfer="bt709", bit_depth=8), request(codec="av1"), no_nvenc_caps
    )
    assert plan.tier is Tier.SOFTWARE
    assert plan.encoder.name == "libsvtav1"
    assert plan.decode is DecodePath.CPU


def test_av1_uses_svtav1_when_the_gpu_has_no_av1_encoder(capped_caps: Capabilities) -> None:
    plan = build_plan(source(color_transfer="bt709"), request(codec="av1"), capped_caps)
    assert plan.tier is Tier.SOFTWARE
    assert plan.encoder.name == "libsvtav1"
    # ... but H.264 still gets the GPU
    h264 = build_plan(source(color_transfer="bt709"), request(codec="h264"), capped_caps)
    assert h264.tier is Tier.GPU


def test_no_encoder_at_all_raises() -> None:
    bare = Capabilities(encoders=frozenset({"aac"}))
    with pytest.raises(RuntimeError, match="no encoder available"):
        build_plan(source(), request(codec="av1"), bare)


# ---------------------------------------------------------------------------
# HDR / Dolby Vision
# ---------------------------------------------------------------------------


def test_hdr10_auto_passthrough_by_default(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(), request(), nvenc_caps)
    assert plan.hdr is HdrAction.PASSTHROUGH
    assert plan.ten_bit
    assert "p010le" in plan.video_filters[-1]


def test_dolby_vision_profile_5_is_tonemapped_on_gpu(nvenc_caps: Capabilities) -> None:
    dv = source(has_dolby_vision=True, dv_profile=5, color_transfer="smpte2084")
    plan = build_plan(dv, request(), nvenc_caps)
    assert plan.hdr is HdrAction.TONE_MAP_GPU
    # DV P5 has no HDR10 base layer, so it must not be decoded by NVDEC; the
    # chosen GPU tonemap is then applied on the CPU-side frames that result.
    assert plan.decode is DecodePath.CPU
    assert any("tonemap" in f for f in plan.video_filters)
    assert not plan.ten_bit


def test_dolby_vision_tonemap_writes_bt709_tags(nvenc_caps: Capabilities) -> None:
    dv = source(has_dolby_vision=True, dv_profile=8)
    plan = build_plan(dv, request(), nvenc_caps)
    from vidconvert.ffmpeg_cmd import color_tags

    tags = color_tags(plan, dv)
    assert tags[tags.index("-color_trc") + 1] == "bt709"
    assert "smpte2084" not in tags


def test_dolby_vision_profile_7_keeps_hdr10_base_layer(nvenc_caps: Capabilities) -> None:
    dv = source(has_dolby_vision=True, dv_profile=7, dv_bl_signal_compatibility_id=6)
    plan = build_plan(dv, request(), nvenc_caps)
    assert plan.hdr is HdrAction.PASSTHROUGH


def test_explicit_tonemap_for_hdr10(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(), request(hdr="tone_map"), nvenc_caps)
    assert plan.hdr is HdrAction.TONE_MAP_GPU
    assert not plan.ten_bit


def test_tonemap_falls_back_to_cpu_without_libplacebo() -> None:
    caps = Capabilities(
        encoders=frozenset({"av1_nvenc", "h264_nvenc"}),
        filters=frozenset({"scale_cuda", "zscale", "tonemap", "format"}),
        hwaccels=frozenset({"cuda"}),
    )
    plan = build_plan(source(), request(hdr="tone_map"), caps)
    assert plan.hdr is HdrAction.TONE_MAP_CPU
    assert plan.decode is DecodePath.CPU
    assert any("zscale" in f for f in plan.video_filters)


def test_hlg_source_is_tonemapped(nvenc_caps: Capabilities) -> None:
    hlg = source(color_transfer="arib-std-b67")
    plan = build_plan(hlg, request(), nvenc_caps)
    assert plan.hdr is HdrAction.TONE_MAP_GPU


def test_hdr_passthrough_for_h264_warns(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(), request(codec="h264", hdr="passthrough"), nvenc_caps)
    assert any("HDR passthrough" in w for w in plan.warnings)
    # An explicit passthrough keeps the HDR pipeline: High 10, not 8-bit PQ.
    assert plan.hdr is HdrAction.PASSTHROUGH
    assert plan.ten_bit
    assert plan.profile.profile == "high10"


def test_hdr_auto_tonemaps_for_h264(nvenc_caps: Capabilities) -> None:
    """H.264 is the "plays anywhere" choice, so AUTO must not hand back PQ."""
    assert resolve_hdr(source(), request(codec="h264"), nvenc_caps) is (HdrAction.TONE_MAP_GPU)
    plan = build_plan(source(), request(codec="h264"), nvenc_caps)
    assert plan.hdr is HdrAction.TONE_MAP_GPU
    assert not plan.ten_bit
    assert plan.profile.pix_fmt == "yuv420p"
    assert plan.profile.profile == "high"
    assert "libplacebo" in plan.video_filters[-1]


def test_hdr_auto_tonemaps_for_h264_with_only_cpu_tonemap() -> None:
    caps = Capabilities(
        encoders=frozenset({"h264_nvenc"}),
        filters=frozenset({"scale_cuda", "zscale", "tonemap", "format"}),
        hwaccels=frozenset({"cuda"}),
    )
    assert resolve_hdr(source(), request(codec="h264"), caps) is HdrAction.TONE_MAP_CPU


def test_hdr_auto_keeps_passthrough_for_av1(nvenc_caps: Capabilities) -> None:
    """The AV1 path is unchanged: HDR10 in, 10-bit BT.2020/PQ out."""
    assert resolve_hdr(source(), request(codec="av1"), nvenc_caps) is HdrAction.PASSTHROUGH


def test_hdr_auto_with_no_tonemapping_capability_leaves_hdr_untouched() -> None:
    # An NVENC build without scale_cuda/cuda hwaccel or any tone mapper is the
    # only way AUTO cannot deliver SDR: nothing is available to convert it.
    bare = Capabilities(encoders=frozenset({"h264_nvenc", "libx264"}))
    plan = build_plan(source(), request(codec="h264"), bare)
    assert plan.hdr is HdrAction.NONE
    assert plan.ten_bit  # untouched HDR keeps its 10 bits and PQ tags
    assert plan.profile.pix_fmt == "yuv420p10le"


def test_software_h264_passthrough_is_high10() -> None:
    caps = Capabilities(encoders=frozenset({"libx264"}))
    plan = build_plan(source(), request(codec="h264", hdr="passthrough"), caps)
    assert plan.tier is Tier.SOFTWARE
    assert plan.ten_bit
    assert plan.profile.pix_fmt == "yuv420p10le"
    assert plan.profile.profile == "high10"


def test_sdr_source_has_no_hdr_action(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(color_transfer="bt709", bit_depth=8), request(), nvenc_caps)
    assert plan.hdr is HdrAction.NONE
    assert not plan.ten_bit


def test_resolve_hdr_returns_none_for_sdr(no_nvenc_caps: Capabilities) -> None:
    assert resolve_hdr(source(color_transfer="bt709"), request(), no_nvenc_caps) is HdrAction.NONE


# ---------------------------------------------------------------------------
# geometry: scaling, rotation, frame rate, interlacing
# ---------------------------------------------------------------------------


def test_downscale_preserves_aspect_ratio(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(), request(height=1080), nvenc_caps)
    assert (plan.scale.width, plan.scale.height) == (1920, 1080)


def test_scale_is_skipped_for_upscale_requests(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(width=1920, height=1080), request(height=2160), nvenc_caps)
    assert plan.scale.is_identity


def test_odd_heights_snap_to_even_numbers() -> None:
    scale = compute_scale(source(width=1920, height=1080), request(height=719))
    assert scale.height == 718
    assert scale.width % 2 == 0


@pytest.mark.parametrize(
    ("rotation", "expected"),
    [(0, 0), (90, 90), (-90, 270), (180, 180), (-180, 180), (270, 270), (360, 0), (45, 0)],
)
def test_normalize_rotation(rotation: int, expected: int) -> None:
    assert normalize_rotation(rotation) == expected


def test_rotation_is_applied_with_transpose_cuda(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(rotation=90), request(), nvenc_caps)
    assert plan.rotate == 90
    assert "transpose_cuda=dir=1" in plan.video_filters


def test_rotation_is_ignored_on_request(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(rotation=90), request(rotation=Rotation.IGNORE), nvenc_caps)
    assert plan.rotate == 0


def test_interlaced_hevc_source_gets_bwdif_cuda(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(field_order="tt", video_codec="hevc"), request(), nvenc_caps)
    assert plan.deinterlace
    assert plan.decode is DecodePath.CUDA
    assert "bwdif_cuda" in plan.video_filters


def test_interlaced_h264_falls_back_to_cpu_deinterlacing(nvenc_caps: Capabilities) -> None:
    # 1080i24 AVC PAFF has no field-order signalling NVDEC can act on reliably,
    # so the decode path stays on the CPU where bwdif can do the job.
    plan = build_plan(source(field_order="tt", video_codec="h264"), request(), nvenc_caps)
    assert plan.deinterlace
    assert any(f.startswith("bwdif=") for f in plan.video_filters)


def test_interlace_off_keeps_fields(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(field_order="tt"), request(deinterlace="off"), nvenc_caps)
    assert not plan.deinterlace


def test_high_frame_rate_is_capped_to_60() -> None:
    high = source(fps=120)
    assert effective_fps(high, request()) == 60.0
    assert effective_fps(high, request(fps=30)) == 30.0


def test_frame_rate_change_adds_a_device_side_fps_filter(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(fps=120), request(), nvenc_caps)
    assert "fps=fps=60" in plan.video_filters
    assert "format=nv12" in plan.video_filters


# ---------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------


def test_truehd_atmos_is_folded_to_eac3() -> None:
    plans = plan_audio(source(), request(audio="copy", audio_bitrate_kbps=640))
    assert [p.action for p in plans] == ["encode", "copy"]
    assert plans[0].encoder == "eac3"
    assert plans[0].channels_out == 8
    assert "no MP4 mapping" in plans[0].note
    assert plans[1].action == "copy"


def test_stereo_request_downmixes_everything() -> None:
    plans = plan_audio(source(), request(channels="stereo"))
    assert all(p.action == "encode" for p in plans)
    assert all(p.channels_out == 2 for p in plans)


def test_surround_5_1_downmix() -> None:
    plans = plan_audio(source(), request(channels="5.1"))
    assert all(p.channels_out <= 6 for p in plans)


def test_aac_is_copied_when_compatible() -> None:
    src = source(audio_codecs=["aac"], audio_channels=[2], audio_layouts=["stereo"])
    plans = plan_audio(src, request())
    assert plans[0].action == "copy"
    assert plans[0].strict == ""


def test_opus_keeps_strict_flag_when_copied() -> None:
    src = source(audio_codecs=["opus"], audio_channels=[2], audio_layouts=["stereo"])
    plans = plan_audio(src, request())
    assert plans[0].action == "copy"
    assert plans[0].strict == "-2"


def test_forced_opus_reduces_7_1_to_stereo() -> None:
    plans = plan_audio(source(), request(audio="opus"))
    assert plans[0].encoder == "libopus"
    assert plans[0].channels_out == 2


def test_max_audio_streams_limits_tracks() -> None:
    plans = plan_audio(source(), request(max_audio_streams=1))
    assert len(plans) == 1


def test_zero_audio_streams_means_no_audio() -> None:
    assert plan_audio(source(), request(max_audio_streams=0)) == []


def test_eac3_request_keeps_7_1() -> None:
    plans = plan_audio(source(), request(audio="eac3"))
    assert plans[0].encoder == "eac3"
    assert plans[0].channels_out == 8


# ---------------------------------------------------------------------------
# segmentation
# ---------------------------------------------------------------------------


def test_short_inputs_are_not_segmented() -> None:
    count, bounds = plan_segments(source(duration=20.0), tier=Tier.GPU, gpu_count=2)
    assert count == 1
    assert bounds == [(0.0, 20.0)]


def test_software_tier_is_not_segmented() -> None:
    count, _ = plan_segments(source(duration=7200.0), tier=Tier.SOFTWARE, gpu_count=2)
    assert count == 1


def test_single_gpu_job_is_not_segmented() -> None:
    count, _ = plan_segments(source(duration=7200.0), tier=Tier.GPU, gpu_count=1)
    assert count == 1


def test_two_gpus_split_the_timeline_in_two() -> None:
    count, bounds = plan_segments(source(duration=3600.0), tier=Tier.GPU, gpu_count=2)
    assert count == 2
    assert bounds[0][0] == 0.0
    assert bounds[-1][1] == 3600.0
    # contiguous, no gaps
    assert all(end == start for (_, end), (start, _) in itertools.pairwise(bounds))


def test_hybrid_uses_three_engines_per_gpu() -> None:
    count, _ = plan_segments(source(duration=3600.0), tier=Tier.HYBRID, gpu_count=1)
    assert count == 3


def test_hybrid_scales_with_gpus() -> None:
    count, _ = plan_segments(source(duration=3600.0), tier=Tier.HYBRID, gpu_count=2)
    assert count == 6


def test_single_gpu_av1_job_uses_nvenc_engine_striping(
    nvenc_caps: Capabilities,
) -> None:
    """No segments on one GPU -- but the encode still spans all 3 NVENC engines."""
    plan = build_plan(source(duration=4000), request(codec="av1"), nvenc_caps, gpu_count=1)
    assert plan.tier is Tier.GPU
    assert plan.segment_count == 1
    from vidconvert.ffmpeg_cmd import encoder_args

    args = encoder_args(plan)
    assert args[args.index("-split_encode_mode") + 1] == "forced"


def test_h264_never_uses_split_encode(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(duration=4000), request(codec="h264"), nvenc_caps, gpu_count=1)
    assert not plan.split_encode


# ---------------------------------------------------------------------------
# engine warnings
# ---------------------------------------------------------------------------


def test_software_fallback_is_reported(no_nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(color_transfer="bt709"), request(), no_nvenc_caps)
    assert plan.tier is Tier.SOFTWARE


def test_dense_source_gets_a_quality_hint(nvenc_caps: Capabilities) -> None:
    dense = source(bit_rate=300_000_000, color_transfer="bt709", bit_depth=8)
    plan = build_plan(dense, request(), nvenc_caps)
    assert any("bits/pixel" in w for w in plan.warnings)


def test_light_source_does_not_get_a_hint(nvenc_caps: Capabilities) -> None:
    light = source(bit_rate=4_000_000, video_codec="h264", color_transfer="bt709", bit_depth=8)
    plan = build_plan(light, request(), nvenc_caps)
    assert not any("bits/pixel" in w for w in plan.warnings)


def test_8k_input_gets_a_resolution_warning(nvenc_caps: Capabilities) -> None:
    giant = source(width=7680, height=4320)
    plan = build_plan(giant, request(), nvenc_caps)
    assert any("NVENC limit" in w for w in plan.warnings)


def test_quality_dial_maps_to_native_encoder_options(nvenc_caps: Capabilities) -> None:
    plan = build_plan(source(), request(quality=18, speed="quality"), nvenc_caps)
    assert plan.profile.quality == 18
    assert plan.profile.speed is Speed.QUALITY
