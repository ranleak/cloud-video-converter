"""Quality ladder: the one client dial maps sanely onto every engine."""

from __future__ import annotations

import pytest

from vidconvert.catalog import (
    NVENC_AV1,
    SVT_AV1,
    X264,
    Tier,
    nvenc_preset,
    nvenc_to_software_quality,
    nvenc_tune,
    resolve_profile,
    svtav1_preset,
    x264_preset,
)
from vidconvert.models import Codec, Speed


def test_nvenc_presets_are_ordered_by_effort() -> None:
    assert nvenc_preset(Speed.FAST) == "p3"
    assert nvenc_preset(Speed.BALANCED) == "p5"
    assert nvenc_preset(Speed.QUALITY) == "p7"


def test_uhq_tuning_except_at_fast() -> None:
    assert nvenc_tune(Speed.FAST) == "hq"
    assert nvenc_tune(Speed.BALANCED) == "uhq"
    assert nvenc_tune(Speed.QUALITY) == "uhq"


def test_svtav1_presets_get_slower_with_quality() -> None:
    assert svtav1_preset(Speed.FAST) > svtav1_preset(Speed.BALANCED) > svtav1_preset(Speed.QUALITY)
    assert svtav1_preset(Speed.BALANCED) == 8


def test_x264_presets_are_named() -> None:
    assert x264_preset(Speed.FAST) == "veryfast"
    assert x264_preset(Speed.BALANCED) == "medium"
    assert x264_preset(Speed.QUALITY) == "slow"


@pytest.mark.parametrize("quality", [1, 2, 18, 24, 40, 51])
def test_software_quality_stays_in_range(quality: int) -> None:
    mapped = nvenc_to_software_quality(quality)
    assert 1 <= mapped <= 51
    assert mapped <= quality  # never *better* than asked, only matched


def test_gpu_av1_profile_is_p010_for_ten_bit() -> None:
    profile = resolve_profile(
        codec=Codec.AV1, speed=Speed.BALANCED, quality=20, tier=Tier.GPU, ten_bit=True
    )
    assert profile.encoder is NVENC_AV1
    assert profile.pix_fmt == "p010le"


def test_hybrid_tier_uses_nvenc() -> None:
    profile = resolve_profile(codec=Codec.AV1, speed=Speed.BALANCED, quality=20, tier=Tier.HYBRID)
    assert profile.encoder.name == "av1_nvenc"


def test_software_tier_uses_svtav1_or_x264() -> None:
    av1 = resolve_profile(codec=Codec.AV1, speed=Speed.FAST, quality=24, tier=Tier.SOFTWARE)
    h264 = resolve_profile(codec=Codec.H264, speed=Speed.FAST, quality=24, tier=Tier.SOFTWARE)
    assert av1.encoder is SVT_AV1
    assert h264.encoder is X264
    assert av1.pix_fmt == "yuv420p"


def test_ten_bit_software_pix_fmts() -> None:
    av1 = resolve_profile(
        codec=Codec.AV1, speed=Speed.FAST, quality=24, tier=Tier.SOFTWARE, ten_bit=True
    )
    h264 = resolve_profile(
        codec=Codec.H264, speed=Speed.FAST, quality=24, tier=Tier.SOFTWARE, ten_bit=True
    )
    assert av1.pix_fmt == "yuv420p10le"
    assert h264.pix_fmt == "yuv420p10le"


def test_vbv_buffer_defaults_to_two_seconds() -> None:
    profile = resolve_profile(
        codec=Codec.AV1,
        speed=Speed.BALANCED,
        quality=24,
        tier=Tier.GPU,
        max_bitrate_kbps=5000,
    )
    assert profile.vbv_bufsize_kbps == 10000


def test_cache_key_distinguishes_tiers() -> None:
    a = resolve_profile(codec=Codec.AV1, speed=Speed.FAST, quality=24, tier=Tier.GPU)
    b = resolve_profile(codec=Codec.AV1, speed=Speed.FAST, quality=24, tier=Tier.SOFTWARE)
    assert a.encoder.cache_key() != b.encoder.cache_key()
