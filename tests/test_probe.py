"""ffprobe parsing: the messy real-world documents are the interesting cases."""

from __future__ import annotations

from typing import Any

import pytest

from vidconvert.probe import pick_source_info


def _video(**overrides: object) -> dict[str, object]:
    stream: dict[str, object] = {
        "index": 0,
        "codec_type": "video",
        "codec_name": "hevc",
        "width": 3840,
        "height": 2160,
        "pix_fmt": "yuv420p10le",
        "avg_frame_rate": "24000/1001",
        "r_frame_rate": "24000/1001",
        "field_order": "progressive",
        "color_transfer": "smpte2084",
        "color_primaries": "bt2020",
        "color_space": "bt2020nc",
        "color_range": "tv",
    }
    stream.update(overrides)
    return stream


def _audio(**overrides: object) -> dict[str, object]:
    stream: dict[str, object] = {
        "index": 1,
        "codec_type": "audio",
        "codec_name": "aac",
        "channels": 2,
        "channel_layout": "stereo",
        "tags": {"language": "eng"},
    }
    stream.update(overrides)
    return stream


def _doc(
    *streams: dict[str, object], duration: str = "120.5", bit_rate: str = "40000000"
) -> dict[str, Any]:
    return {
        "streams": list(streams),
        "format": {
            "format_name": "matroska,webm",
            "duration": duration,
            "size": "602500000",
            "bit_rate": bit_rate,
        },
    }


def test_plain_h264_is_probed() -> None:
    info = pick_source_info(
        _doc(
            _video(
                codec_name="h264",
                pix_fmt="yuv420p",
                color_transfer="bt709",
                color_primaries="bt709",
                color_space="bt709",
                width=1920,
                height=1080,
                avg_frame_rate="30/1",
            ),
            _audio(),
        )
    )
    assert info.video_codec == "h264"
    assert (info.width, info.height) == (1920, 1080)
    assert info.fps == pytest.approx(30.0)
    assert info.bit_depth == 8
    assert not info.is_hdr
    assert info.audio_codecs == ["aac"]
    assert info.audio_languages == ["eng"]


def test_hevc_hdr10_is_10_bit_and_hdr() -> None:
    info = pick_source_info(_doc(_video()))
    assert info.bit_depth == 10
    assert info.has_static_hdr
    assert not info.has_dolby_vision
    assert info.fps == pytest.approx(23.976, rel=1e-3)


def test_dolby_vision_side_data_is_detected() -> None:
    stream = _video(
        side_data_list=[
            {
                "side_data_type": "DOVI configuration record",
                "dv_profile": 8,
                "dv_bl_signal_compatibility_id": 1,
            }
        ]
    )
    info = pick_source_info(_doc(stream))
    assert info.has_dolby_vision
    assert info.dv_profile == 8
    assert info.dv_bl_signal_compatibility_id == 1


def test_dolby_vision_codec_tag_is_detected() -> None:
    info = pick_source_info(_doc(_video(codec_tag_string="dvh1")))
    assert info.has_dolby_vision


def test_truehd_atmos_is_flagged_spatial_and_atmos() -> None:
    info = pick_source_info(
        _doc(
            _video(),
            _audio(
                codec_name="truehd",
                channels=8,
                channel_layout="7.1",
                profile="Dolby TrueHD + Dolby Atmos",
            ),
        )
    )
    assert info.audio_is_spatial
    assert info.audio_is_atmos
    assert info.audio_channels == [8]


def test_eac3_joc_object_audio_is_detected() -> None:
    info = pick_source_info(
        _doc(
            _video(),
            _audio(
                codec_name="eac3", channels=6, channel_layout="5.1(side)", codec_tag_string="joc"
            ),
        )
    )
    assert info.audio_is_spatial
    assert info.audio_is_atmos


def test_many_channel_track_counts_as_spatial() -> None:
    info = pick_source_info(
        _doc(_video(), _audio(codec_name="pcm_s24le", channels=16, channel_layout=""))
    )
    assert info.audio_is_spatial


def test_interlaced_1080i_is_detected() -> None:
    info = pick_source_info(_doc(_video(codec_name="h264", field_order="tt", pix_fmt="yuv420p")))
    assert info.is_interlaced


def test_display_matrix_rotation_swaps_dimensions() -> None:
    stream = _video(width=1920, height=1080)
    stream["side_data_list"] = [{"side_data_type": "Display Matrix", "rotation": -90}]
    info = pick_source_info(_doc(stream))
    assert info.rotation == -90
    assert (info.width_after_rotation, info.height_after_rotation) == (1080, 1920)


def test_rotation_fixture_from_a_real_file() -> None:
    import json
    from pathlib import Path

    doc = json.loads((Path(__file__).parent / "fixtures" / "rotation90_ffprobe.json").read_text())
    info = pick_source_info(doc)
    assert info.rotation == 90
    assert info.width == 320
    assert info.width_after_rotation == 240


def test_duration_falls_back_to_frame_count() -> None:
    doc = _doc(_video(nb_frames="7200"), duration="", bit_rate="")
    info = pick_source_info(doc)
    assert info.duration == pytest.approx(7200 / (24000 / 1001), rel=0.01)


def test_average_frame_rate_falls_back_to_r_frame_rate() -> None:
    info = pick_source_info(_doc(_video(avg_frame_rate="0/0", r_frame_rate="60000/1001")))
    assert info.fps == pytest.approx(59.94, rel=1e-3)


def test_audio_less_and_subtitle_bearing_file() -> None:
    info = pick_source_info(
        _doc(_video(), {"index": 1, "codec_type": "subtitle", "codec_name": "subrip"})
    )
    assert info.audio_codecs == []
    assert info.subtitle_count == 1


def test_attached_picture_is_not_mistaken_for_video() -> None:
    doc = _doc(
        {"index": 0, "codec_type": "audio", "codec_name": "flac"},
        _video(),
    )
    info = pick_source_info(doc)
    assert info.video_codec == "hevc"


def test_no_video_stream_raises() -> None:
    with pytest.raises(ValueError, match="no video stream"):
        pick_source_info(_doc(_audio()))


def test_unknown_pixel_format_defaults_to_8_bit() -> None:
    info = pick_source_info(_doc(_video(pix_fmt="", bits_per_raw_sample="")))
    assert info.bit_depth == 8


@pytest.mark.parametrize(
    ("pix_fmt", "expected"),
    [("yuv420p", 8), ("yuv420p10le", 10), ("p010le", 10), ("yuv422p12le", 12), ("yuv444p", 8)],
)
def test_bit_depth_parsing(pix_fmt: str, expected: int) -> None:
    info = pick_source_info(_doc(_video(pix_fmt=pix_fmt)))
    assert info.bit_depth == expected
