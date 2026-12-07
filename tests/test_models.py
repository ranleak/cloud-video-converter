"""Request validation is the cheapest place to reject bad (billable) work."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from vidconvert.models import (
    AudioMode,
    ChannelLayout,
    Codec,
    ConvertRequest,
    HdrMode,
    Rotation,
    SourceInfo,
    Speed,
)


def test_minimal_volume_request_defaults() -> None:
    request = ConvertRequest(source_key="in/movie.mkv")
    assert request.codec is Codec.AV1
    assert request.speed is Speed.BALANCED
    assert request.quality == 24
    assert request.audio is AudioMode.COPY
    assert request.channels is ChannelLayout.PASSTHROUGH
    assert request.hdr is HdrMode.AUTO
    assert request.rotation is Rotation.AUTO
    assert request.faststart is True
    assert request.multi_gpu is False


def test_url_request_is_accepted() -> None:
    request = ConvertRequest(source_url="https://cdn.example.com/a.mkv", codec=Codec.H264)
    assert request.codec is Codec.H264


@pytest.mark.parametrize(
    "body",
    [
        {},  # neither source
        {"source_url": "https://a/b.mkv", "source_key": "in/b.mkv"},  # both
        {"source_key": "in/a.mkv", "quality": 0},
        {"source_key": "in/a.mkv", "quality": 52},
        {"source_key": "in/a.mkv", "height": 100},
        {"source_key": "in/a.mkv", "fps": 0},
        {"source_key": "in/a.mkv", "codec": "hevc"},
        {"source_key": "in/a.mkv", "audio_bitrate_kbps": 32},
        {"source_key": "in/a.mkv", "max_audio_streams": 99},
        {"source_key": "in/a.mkv", "unknown_field": 1},
    ],
)
def test_invalid_requests_are_rejected(body: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ConvertRequest.model_validate(body)


@pytest.mark.parametrize(
    "url", ["ftp://example.com/a.mkv", "file:///etc/passwd", "example.com/a.mkv", "s3://bucket/a"]
)
def test_source_url_scheme_is_restricted(url: str) -> None:
    with pytest.raises(ValidationError):
        ConvertRequest(source_url=url)


@pytest.mark.parametrize("key", ["../etc/passwd", "in/../../secret", "a/../../b"])
def test_source_key_cannot_escape_the_volume(key: str) -> None:
    with pytest.raises(ValidationError):
        ConvertRequest(source_key=key)


def test_source_key_is_normalised() -> None:
    request = ConvertRequest(source_key="/in/sub/clip.mkv")
    assert request.source_key == "in/sub/clip.mkv"


def test_source_info_hdr_helpers() -> None:
    sdr = SourceInfo(video_codec=Codec.H264, width=1920, height=1080, fps=24)
    assert not sdr.is_hdr and not sdr.has_static_hdr and not sdr.has_dynamic_hdr

    hdr10 = SourceInfo(
        video_codec="hevc",
        width=3840,
        height=2160,
        fps=24,
        color_transfer="smpte2084",
        color_primaries="bt2020",
    )
    assert hdr10.is_hdr and hdr10.has_static_hdr and not hdr10.has_dynamic_hdr

    dolby_vision = SourceInfo(
        video_codec="hevc",
        color_transfer="arib-std-b67",
        has_dolby_vision=True,
        dv_profile=8,
    )
    assert dolby_vision.is_hdr and dolby_vision.has_dynamic_hdr


def test_source_info_rotation_swaps_display_dimensions() -> None:
    rotated = SourceInfo(video_codec=Codec.H264, width=1920, height=1080, rotation=90)
    assert rotated.width_after_rotation == 1080
    assert rotated.height_after_rotation == 1920
    # pixel_rate uses max(fps, 1.0), so a file with no fps still has a rate.
    assert rotated.pixel_rate == pytest.approx(1920 * 1080)


def test_source_info_pixel_rate() -> None:
    info = SourceInfo(width=3840, height=2160, fps=60)
    assert info.pixel_rate == pytest.approx(3840 * 2160 * 60)


def test_source_info_interlaced_detection() -> None:
    assert SourceInfo(field_order="tt").is_interlaced
    assert SourceInfo(field_order="bb").is_interlaced
    assert not SourceInfo(field_order="progressive").is_interlaced
    assert not SourceInfo(field_order="unknown").is_interlaced
