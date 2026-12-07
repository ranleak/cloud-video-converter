"""Build ffmpeg argv vectors from a :class:`~vidconvert.plan.ConversionPlan`.

Commands are built as lists (never shell strings) so paths and URLs containing
spaces or quotes are safe, and so tests can assert on the exact argv.  ffprobe
is the source of truth for what runs; the strings here are constructed only
from enumerated values and validated integers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vidconvert.catalog import (
    SVT_AV1,
    X264,
    nvenc_preset,
    nvenc_tune,
    svtav1_preset,
    x264_preset,
)
from vidconvert.models import Codec, SourceInfo
from vidconvert.plan import ConversionPlan, DecodePath, HdrAction

#: Motion-estimation quality per NVENC preset (higher = slower/better).
_LDKA_SCALE = {"p1": 1, "p2": 2, "p3": 3, "p4": 4, "p5": 5, "p6": 6, "p7": 7}


@dataclass(slots=True)
class SegmentSpec:
    """One independently encoded slice of the timeline."""

    index: int
    start: float
    end: float
    output: str
    gpu_index: int = 0

    @property
    def duration(self) -> float:
        return self.end - self.start


def _fmt_seconds(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".") or "0"


_UNKNOWN = {"", "unknown", "unspecified", "reserved"}


def _tag(value: str, default: str) -> str:
    return default if value in _UNKNOWN else value


def color_tags(plan: ConversionPlan, source: SourceInfo) -> list[str]:
    """Colour metadata for the encoded output.

    * Tonemapped -> BT.709 SDR (the whole point of the conversion).
    * HDR passthrough -> the source's BT.2020/PQ tags, defaulted when the
      source carried none (NVENC does not write VUI colour data itself).
    * Plain SDR -> the source's tags when present, otherwise BT.709, so a
      player does not fall back to guessing and washing the picture out.
    """
    if plan.hdr in {HdrAction.TONE_MAP_GPU, HdrAction.TONE_MAP_CPU}:
        return [
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-color_range", "tv",
        ]  # fmt: skip
    if plan.hdr is HdrAction.PASSTHROUGH:
        return [
            "-colorspace", _tag(source.color_space, "bt2020nc"),
            "-color_primaries", _tag(source.color_primaries, "bt2020"),
            "-color_trc", _tag(source.color_transfer, "smpte2084"),
            "-color_range", _tag(source.color_range, "tv"),
        ]  # fmt: skip
    return [
        "-colorspace", _tag(source.color_space, "bt709"),
        "-color_primaries", _tag(source.color_primaries, "bt709"),
        "-color_trc", _tag(source.color_transfer, "bt709"),
        "-color_range", _tag(source.color_range, "tv"),
    ]  # fmt: skip


def encoder_args(
    plan: ConversionPlan,
    *,
    gpu_index: int = 0,
    split_encode: bool | None = None,
) -> list[str]:
    """Video encoder argv: rate control, presets and engine placement."""
    enc = plan.encoder
    profile = plan.profile
    q = profile.quality
    args: list[str] = ["-c:v", enc.name]
    stripe = plan.split_encode if split_encode is None else split_encode

    if enc is SVT_AV1:
        args += ["-preset", str(svtav1_preset(profile.speed)), "-crf", str(q)]
        args += ["-pix_fmt", profile.pix_fmt]
        # 10-bit end to end where the pipeline allows it; SVT-AV1's default
        # tiling already saturates many-core hosts.
        args += ["-svtav1-params", "tune=0:film-grain=8:enable-overlays=1"]
        return args

    if enc is X264:
        args += ["-preset", x264_preset(profile.speed), "-crf", str(q)]
        args += ["-pix_fmt", profile.pix_fmt]
        if profile.profile:
            args += ["-profile:v", profile.profile]
        return args

    # ---- NVENC ----------------------------------------------------------
    preset = nvenc_preset(profile.speed)
    tune = nvenc_tune(profile.speed)
    args += ["-preset", preset, "-tune", tune]
    args += ["-rc", "vbr", "-cq", str(q), "-b:v", "0", "-multipass", "qres"]
    if profile.max_bitrate_kbps:
        args += [
            "-maxrate", f"{profile.max_bitrate_kbps}k",
            "-bufsize", f"{profile.vbv_bufsize_kbps or profile.max_bitrate_kbps * 2}k",
        ]  # fmt: skip
    args += [
        "-spatial-aq",
        "1",
        "-aq-strength",
        "10",
        "-temporal-aq",
        "1",
        "-rc-lookahead",
        "32",
        "-lookahead_level",
        "auto",
        "-b_ref_mode",
        "middle",
        "-g",
        "240",
        "-forced-idr",
        "1",
    ]
    # NVENC takes NV12/P010 from device memory; software encoders take planar.
    out_fmt = "p010le" if plan.ten_bit else "nv12"
    args += ["-pix_fmt", out_fmt]
    if profile.profile:
        args += ["-profile:v", profile.profile]
    if stripe and enc.codec is Codec.AV1:
        # AV1 is the only codec NVENC can split across engines. ``forced`` lets
        # the driver pick as many horizontal strips as the card has NVENC
        # engines (three on an L40S), which is what we want on a single card;
        # the numbered modes would pin a strip count and idle engines on other
        # SKUs. H.264/HEVC reject this option entirely.
        args += ["-split_encode_mode", "forced"]
    if gpu_index:
        args += ["-gpu", str(gpu_index)]
    return args


def decode_args(plan: ConversionPlan, *, hwaccel: bool = True) -> list[str]:
    """Input-side acceleration flags; must precede ``-i``."""
    if hwaccel and plan.decode is DecodePath.CUDA:
        return ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    return []


def seek_args(spec: SegmentSpec | None) -> list[str]:
    """Fast input seeking: keyframe-accurate to *before* the cut, then precise."""
    if spec is None or spec.start == 0:
        return []
    # -ss before -i seeks on keyframes (fast); the extra -ss after -i trims
    # the sub-second remainder without decoding from the start of the file.
    return ["-ss", _fmt_seconds(spec.start)]


def _audio_args(plan: ConversionPlan) -> list[str]:
    """One ``-map``/encoder pair per kept audio stream, with layout clamps."""
    if not plan.audio:
        return ["-an"]
    args: list[str] = []
    for audio in plan.audio:
        out = f"0:a:{audio.stream_index}?"
        args += ["-map", out]
        if audio.action == "copy":
            args += [f"-c:a:{audio.stream_index}", "copy"]
            if audio.strict:
                args += ["-strict", audio.strict]
            continue
        args += [f"-c:a:{audio.stream_index}", audio.encoder]
        args += [f"-b:a:{audio.stream_index}", f"{audio.bitrate_kbps}k"]
        if audio.encoder == "libopus":
            args += [f"-vbr:a:{audio.stream_index}", "on"]
        if audio.channels_out:
            args += [f"-ac:a:{audio.stream_index}", str(audio.channels_out)]
        if audio.strict:
            args += ["-strict", audio.strict]
        args += [f"-metadata:s:a:{audio.stream_index}", f"language={audio.language or 'und'}"]
    return args


def _subtitle_args(plan: ConversionPlan) -> list[str]:
    if not plan.subtitles:
        return []
    return ["-map", "0:s?", "-c:s", "mov_text", "-disposition:s:0", "default"]


def segment_command(
    plan: ConversionPlan,
    source: SourceInfo,
    spec: SegmentSpec,
    *,
    input_url: str,
    input_args: list[str] | None = None,
    gpu_index: int = 0,
) -> list[str]:
    """Encode one timeline slice into ``spec.output``.

    Each segment is encoded independently so segments can run in parallel on
    separate GPUs (or on separate NVENC engines).  Segment boundaries are
    aligned to keyframes by ffmpeg's input-side ``-ss``.
    """
    args: list[str] = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    args += decode_args(plan)
    if input_args:
        args += input_args
    args += seek_args(spec)
    args += ["-i", input_url]
    args += ["-t", _fmt_seconds(spec.duration)]

    args += ["-map", "0:v:0"]
    if plan.video_filters:
        args += ["-vf", ",".join(plan.video_filters)]
    args += encoder_args(plan, gpu_index=gpu_index)
    args += color_tags(plan, source)
    args += _audio_args(plan)
    args += _subtitle_args(plan)
    args += [] if plan.subtitles else ["-sn"]
    # Segments must not repeat the source chapters; the final join drops them.
    args += ["-map_chapters", "-1"]
    args += ["-f", "mp4", spec.output]
    return args


def concat_command(
    list_file: str,
    *,
    output: str,
    faststart: bool = True,
    plan: ConversionPlan | None = None,
    source: SourceInfo | None = None,
) -> list[str]:
    """Join finished MP4 segments without re-encoding.

    Each segment is a final-form MP4 (same stream parameters), so the concat
    demuxer only splices sample tables: no decode, no encode, and the drop of
    the intermediate MP4 header costs a few kilobytes.
    """
    args: list[str] = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    args += ["-f", "concat", "-safe", "0", "-i", list_file]
    args += ["-map", "0", "-c", "copy"]
    if plan is not None and source is not None:
        args += color_tags(plan, source)
    if faststart:
        args += ["-movflags", "+faststart"]
    args += ["-f", "mp4", output]
    return args


def concat_list_file(segments: list[SegmentSpec], path: str) -> str:
    """Write a concat demuxer manifest; returns the path for logging."""
    lines = ["ffconcat version 1.0"]
    for seg in segments:
        escaped = seg.output.replace("'", r"'\''")
        lines.append(f"file '{escaped}'")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def remux_command(
    *,
    source: str,
    output: str,
    faststart: bool = True,
    extra_maps: list[str] | None = None,
) -> list[str]:
    """Remux the encoded segments' stream into a clean MP4."""
    args: list[str] = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", source,
    ]  # fmt: skip
    args += extra_maps or ["-map", "0"]
    args += ["-c", "copy"]
    if faststart:
        args += ["-movflags", "+faststart"]
    args += ["-f", "mp4", output]
    return args


def probe_args(url: str, *, timeout_s: int = 30) -> list[str]:
    from vidconvert.probe import ffprobe_args

    args = ["ffprobe", *ffprobe_args(url)]
    args += ["-rw_timeout", str(timeout_s * 1_000_000)]
    return args


def download_args(url: str, output: str) -> list[str]:
    """ffmpeg doubles as a very robust HTTP fetcher (retries, TLS, redirects)."""
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-rw_timeout",
        "30000000",
        "-reconnect",
        "1",
        "-reconnect_streamed",
        "1",
        "-reconnect_delay_max",
        "10",
        "-i",
        url,
        "-c",
        "copy",
        output,
    ]  # fmt: skip


__all__ = [
    "SegmentSpec",
    "color_tags",
    "concat_command",
    "decode_args",
    "download_args",
    "encoder_args",
    "probe_args",
    "remux_command",
    "seek_args",
    "segment_command",
]
