"""Turn ``ffprobe -print_format json`` output into a typed :class:`SourceInfo`.

This module is deliberately free of any process-spawning code so the parsing
rules (Dolby Vision detection, rotation, spatial audio) are unit-testable from
captured ffprobe JSON fixtures.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from vidconvert.models import SourceInfo

#: Substrings that mark a channel layout as "object based" / spatial.  These
#: come from several encoders/demuxers so we match loosely and normalise.
_SPATIAL_LAYOUT_TOKENS = ("atmos", "spatial", "joc", "16 channels", "immersive")

#: FFmpeg names the four channel-based downmixes of an Atmos/JOC track like
#: ``5.1(side)``; anything above 7.1 channels is certain to be object-based.
_MAX_CHANNEL_BASED_LAYOUT = 8

_DURATION_RE = re.compile(r"^(?P<num>\d+(?:\.\d+)?)")


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "N/A":
            return default
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _parse_fraction(value: str | None, default: float = 0.0) -> float:
    if not value:
        return default
    if "/" in value:
        num, _, den = value.partition("/")
        try:
            den_f = float(den)
            return float(num) / den_f if den_f else default
        except ValueError:
            return default
    return _as_float(value, default)


def _rotation_from_stream(stream: Mapping[str, Any]) -> int:
    """Read the display matrix rotation ffprobe puts in ``side_data_list``."""
    for side in stream.get("side_data_list") or []:
        if not isinstance(side, Mapping):
            continue
        if "rotation" in side:
            return round(_as_float(side.get("rotation")))
    # Some muxers put it directly on the stream tags.
    tags = stream.get("tags") or {}
    if isinstance(tags, Mapping) and "rotate" in tags:
        return _as_int(tags.get("rotate"))
    return 0


def _dolby_vision_from_side_data(
    stream: Mapping[str, Any],
) -> tuple[bool, int | None, int | None]:
    """Return ``(has_dv, profile, bl_signal_compatibility_id)``."""
    for side in stream.get("side_data_list") or []:
        if not isinstance(side, Mapping):
            continue
        kind = str(side.get("side_data_type", ""))
        if "dovi" in kind.lower() or "dolby vision" in kind.lower():
            profile = _as_int(side.get("dv_profile"), -1)
            bl = _as_int(side.get("dv_bl_signal_compatibility_id"), -1)
            return True, (profile if profile >= 0 else None), (bl if bl >= 0 else None)
    # Mkvtoolnix marks the codec tag as ``dvhe`` / ``dvh1`` inside an HEVC stream.
    codec_tag = str(stream.get("codec_tag_string", "")).lower()
    if codec_tag in {"dvhe", "dvh1", "dva1", "dvav"}:
        return True, None, None
    return False, None, None


#: Planar formats put the depth after "p": ``yuv420p10le`` -> 10.
_PLANAR_DEPTH = re.compile(r"p(\d{2})(?:le|be)?$")
#: Semi-planar formats encode the *container* bits in a 3-digit name:
#: ``p010le`` -> 10, ``p016le`` -> 16, ``p210le`` -> 10.
_SEMIPLANAR_DEPTH = re.compile(r"p(\d{3})(?:le|be)?$")


def _bit_depth(pix_fmt: str, stream: Mapping[str, Any]) -> int:
    """Bit depth from the pixel format name, then the stream, then 8."""
    fmt = pix_fmt or ""
    semi = _SEMIPLANAR_DEPTH.search(fmt)
    if semi:
        return _as_int(semi.group(1)[-2:], 8)
    planar = _PLANAR_DEPTH.search(fmt)
    if planar:
        bits = int(planar.group(1))
        if bits in {9, 10, 12, 14, 16}:
            return 10 if bits <= 10 else (12 if bits <= 12 else 16)
    fallback = _as_int(stream.get("bits_per_raw_sample"), 8) or 8
    return 10 if 8 < fallback <= 10 else fallback


def _is_spatial_audio(stream: Mapping[str, Any], channels: int, layout: str) -> bool:
    layout_l = layout.lower()
    if any(token in layout_l for token in _SPATIAL_LAYOUT_TOKENS):
        return True
    profile = str(stream.get("profile", "")).lower()
    codec_tag = str(stream.get("codec_tag_string", "")).lower()
    if "atmos" in profile or "joc" in profile or "joc" in codec_tag:
        return True
    # TrueHD/EC3 with an object-audio extension reports many channels.
    return channels > _MAX_CHANNEL_BASED_LAYOUT


def _is_atmos(stream: Mapping[str, Any]) -> bool:
    profile = str(stream.get("profile", "")).lower()
    codec_tag = str(stream.get("codec_tag_string", "")).lower()
    return "atmos" in profile or codec_tag in {"joc", "dby1"} or "joc" in codec_tag


def _streams_by_type(probe: Mapping[str, Any], kind: str) -> list[Mapping[str, Any]]:
    return [
        s
        for s in probe.get("streams") or []
        if isinstance(s, Mapping) and s.get("codec_type") == kind
    ]


def pick_source_info(probe: Mapping[str, Any]) -> SourceInfo:
    """Build a :class:`SourceInfo` from a parsed ffprobe document.

    Raises :class:`ValueError` when the document has no video stream.
    """
    videos = _streams_by_type(probe, "video")
    if not videos:
        raise ValueError("input has no video stream")

    video = videos[0]
    fmt = probe.get("format") or {}
    if not isinstance(fmt, Mapping):
        fmt = {}

    width = _as_int(video.get("width"))
    height = _as_int(video.get("height"))
    rotation = _rotation_from_stream(video)

    # ffprobe returns avg_frame_rate as a rational; r_frame_rate is the fallback.
    fps = _parse_fraction(video.get("avg_frame_rate"))
    if fps <= 0:
        fps = _parse_fraction(video.get("r_frame_rate"), 0.0)

    nb_frames_raw = video.get("nb_frames")
    nb_frames = _as_int(nb_frames_raw, -1)
    pix_fmt = str(video.get("pix_fmt", ""))
    has_dv, dv_profile, dv_bl = _dolby_vision_from_side_data(video)

    audios = _streams_by_type(probe, "audio")
    audio_codecs: list[str] = []
    audio_channels: list[int] = []
    audio_layouts: list[str] = []
    audio_languages: list[str] = []
    spatial = atmos = False
    for stream in audios:
        codec = str(stream.get("codec_name", ""))
        channels = _as_int(stream.get("channels"))
        layout = str(stream.get("channel_layout", "") or "")
        audio_codecs.append(codec)
        audio_channels.append(channels)
        audio_layouts.append(layout)
        tags = stream.get("tags") or {}
        lang = ""
        if isinstance(tags, Mapping):
            lang = str(tags.get("language", "") or "")
        audio_languages.append(lang)
        spatial = spatial or _is_spatial_audio(stream, channels, layout)
        atmos = atmos or _is_atmos(stream)

    duration = _as_float(fmt.get("duration"))
    if duration <= 0:
        match = _DURATION_RE.match(str(fmt.get("duration", "0")))
        duration = float(match.group("num")) if match else 0.0
    if duration <= 0 and fps > 0 and nb_frames > 0:
        duration = nb_frames / fps

    return SourceInfo(
        duration=duration,
        format_name=str(fmt.get("format_name", "")),
        size_bytes=_as_int(fmt.get("size")),
        bit_rate=_as_int(fmt.get("bit_rate")),
        video_codec=str(video.get("codec_name", "")),
        width=width,
        height=height,
        fps=fps,
        nb_frames=nb_frames if nb_frames > 0 else None,
        pix_fmt=pix_fmt,
        bit_depth=_bit_depth(pix_fmt, video),
        profile=str(video.get("profile", "")),
        level=_as_int(video.get("level")),
        field_order=str(video.get("field_order", "progressive") or "progressive"),
        rotation=rotation,
        color_primaries=str(video.get("color_primaries", "") or ""),
        color_transfer=str(video.get("color_transfer", "") or ""),
        color_space=str(video.get("color_space", "") or ""),
        color_range=str(video.get("color_range", "") or ""),
        has_dolby_vision=has_dv,
        dv_profile=dv_profile,
        dv_bl_signal_compatibility_id=dv_bl,
        audio_codecs=audio_codecs,
        audio_channels=audio_channels,
        audio_layouts=audio_layouts,
        audio_languages=audio_languages,
        audio_is_spatial=spatial,
        audio_is_atmos=atmos,
        subtitle_count=len(_streams_by_type(probe, "subtitle")),
    )


def ffprobe_args(url: str) -> Sequence[str]:
    """Argument vector for a full-detail probe (used by the worker)."""
    return [
        "-hide_banner",
        "-loglevel",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-show_entries",
        "stream=index,codec_type,codec_name,profile,level,width,height,pix_fmt,"
        "bits_per_raw_sample,avg_frame_rate,r_frame_rate,nb_frames,field_order,"
        "color_primaries,color_transfer,color_space,color_range,channels,"
        "channel_layout,codec_tag_string:stream_tags=language,rotate:"
        "stream_side_data=rotation:stream_side_data_list=side_data_type,"
        "rotation,dv_profile,dv_bl_signal_compatibility_id",
        url,
    ]


__all__ = ["ffprobe_args", "pick_source_info"]
