"""Encoder catalog: hardware (NVENC) and software fallbacks, with quality ladders.

The goal is *quality parity at the same CRF-ish dial* across engines, so a
request that lands on the software fallback (an NVENC-less GPU, e.g. a rented
H100) still produces the same shape of file, just slower.

Quality model
-------------
Clients speak one dial, ``quality`` (1-51, default 24, x264 CRF semantics).
Each encoder maps it natively:

* NVENC: ``-rc vbr -cq Q -b:v 0 -maxrate .. -bufsize 2*maxrate``
* SVT-AV1: ``-crf Q -preset <0..13>``
* x264: ``-crf Q -preset <ultrafast..veryslow>``

NVENC has a compressed dynamic range versus x264 (its CQ 24 is roughly x264
CRF 24-26 subjectively), so we expose :func:`nvenc_to_software_quality` for
calibration in both directions and clamp rather than wander out of range.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from vidconvert.models import Codec, Speed


class Tier(StrEnum):
    """Which encoder to actually run for a codec."""

    #: Zero-copy GPU decode -> GPU scale -> ``*_nvenc``. The fast path.
    GPU = "gpu"
    #: CPU decode/scale -> ``libsvtav1`` (1 GPU) or NVENC AV1 split across 2-8 GPUs.
    HYBRID = "hybrid"
    #: CPU decode/scale -> ``libsvtav1`` with a long-running server (``--multi-gpu``).
    SOFTWARE = "software"


@dataclass(frozen=True, slots=True)
class EncoderSpec:
    """Static description of one ffmpeg video encoder."""

    name: str
    codec: Codec
    hardware: bool
    tier: Tier
    #: True when the encoder can take ``-preset``; values differ per encoder.
    supports_preset: bool = True
    #: True when the encoder scale is inverted (higher = slower/better).
    preset_higher_is_better: bool = False

    def cache_key(self) -> str:
        return f"{self.name}:tier={self.tier.value}"


NVENC_AV1 = EncoderSpec("av1_nvenc", Codec.AV1, True, Tier.GPU)
NVENC_H264 = EncoderSpec("h264_nvenc", Codec.H264, True, Tier.GPU)
#: ``av1_nvenc`` split across every NVENC engine (``-split_encode_mode forced``).
NVENC_AV1_STRIPED = EncoderSpec("av1_nvenc", Codec.AV1, True, Tier.HYBRID)
SVT_AV1 = EncoderSpec("libsvtav1", Codec.AV1, False, Tier.SOFTWARE)
X264 = EncoderSpec("libx264", Codec.H264, False, Tier.SOFTWARE)


def nvenc_preset(speed: Speed) -> str:
    """Map the speed dial to an NVENC ``p*`` preset.

    ``p5`` is the measured sweet spot from the reference NVENC pipeline: it
    beats ``p6``/``p7`` on quality-per-second, and ``uhq`` tuning adds ~1.7 VMAF
    at *fewer* bits, so it is used for every tier except ``fast``.
    """
    return {
        Speed.FAST: "p3",
        Speed.BALANCED: "p5",
        Speed.QUALITY: "p7",
    }[speed]


def nvenc_tune(speed: Speed) -> str:
    """``uhq`` (ultra high quality) pays for itself except at ``fast``."""
    return {
        Speed.FAST: "hq",
        Speed.BALANCED: "uhq",
        Speed.QUALITY: "uhq",
    }[speed]


def svtav1_preset(speed: Speed) -> int:
    """SVT-AV1 ``-preset``: 0 slowest/quality .. 13 fastest.

    ``8`` is the documented real-time-ish balance on many-core hosts; ``6``
    buys noticeably better quality for a modest cost when the client asked for
    it, and ``10`` keeps latency low.
    """
    return {
        Speed.FAST: 10,
        Speed.BALANCED: 8,
        Speed.QUALITY: 4,
    }[speed]


def x264_preset(speed: Speed) -> str:
    return {
        Speed.FAST: "veryfast",
        Speed.BALANCED: "medium",
        Speed.QUALITY: "slow",
    }[speed]


def nvenc_to_software_quality(quality: int) -> int:
    """Map an NVENC ``cq`` to a comparable x264/AV1 ``crf``.

    NVENC's quantiser grid is coarser and its psychovisual model weaker, so an
    equal numeric value looks *worse* than x264/CRF. Shifting by -2 (better)
    calibrates them without leaving the valid 1-51 range.
    """
    return max(1, min(51, quality - 2))


def svtav1_chunks(speed: Speed) -> int:
    """Chunked parallelism for ``libsvtav1`` when run in a single process.

    Each chunk is still CVBR-encoded; ``--pred-struct 1`` keeps the chunk
    boundaries intra-only so joins are clean.
    """
    return {Speed.FAST: 4, Speed.BALANCED: 3, Speed.QUALITY: 2}[speed]


@dataclass(slots=True)
class QualityProfile:
    """Resolved encoder settings for one job."""

    encoder: EncoderSpec
    codec: Codec
    quality: int
    speed: Speed
    max_bitrate_kbps: int | None = None
    pix_fmt: str = "yuv420p"
    profile: str = ""
    level: str = ""
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def vbv_bufsize_kbps(self) -> int | None:
        """Two-second VBV window; short enough for scene changes, long enough
        to let a high-bitrate source trough without visible pumping."""
        if self.max_bitrate_kbps is None:
            return None
        return self.max_bitrate_kbps * 2


def resolve_profile(
    *,
    codec: Codec,
    speed: Speed,
    quality: int,
    tier: Tier,
    max_bitrate_kbps: int | None = None,
    ten_bit: bool = False,
) -> QualityProfile:
    """Pick the concrete encoder + pixel format + profile for a request."""
    if tier is Tier.GPU or tier is Tier.HYBRID:
        encoder = NVENC_AV1 if codec is Codec.AV1 else NVENC_H264
        if tier is Tier.HYBRID:
            encoder = NVENC_AV1_STRIPED
    else:
        encoder = SVT_AV1 if codec is Codec.AV1 else X264

    pix_fmt = "p010le" if ten_bit else "yuv420p"
    if encoder is X264:
        pix_fmt = "yuv420p10le" if ten_bit else "yuv420p"
    if encoder is SVT_AV1:
        pix_fmt = "yuv420p10le" if ten_bit else "yuv420p"

    profile = ""
    level = ""
    if encoder is X264 and ten_bit:
        # libx264 would select High 10 itself; being explicit keeps the argv
        # auditable and mirrors the NVENC path.
        profile = "high10"
    if encoder is NVENC_H264 and ten_bit:
        # High 10 has patchy hardware support; NVENC advertises it, but players
        # are the risk. Callers only get here when HDR passthrough was asked for.
        profile = "high10"
    if encoder is NVENC_H264 and not ten_bit:
        profile = "high"
    return QualityProfile(
        encoder=encoder,
        codec=codec,
        quality=quality,
        speed=speed,
        max_bitrate_kbps=max_bitrate_kbps,
        pix_fmt=pix_fmt,
        profile=profile,
        level=level,
    )


__all__ = [
    "NVENC_AV1",
    "NVENC_AV1_STRIPED",
    "NVENC_H264",
    "SVT_AV1",
    "X264",
    "EncoderSpec",
    "QualityProfile",
    "Tier",
    "nvenc_preset",
    "nvenc_to_software_quality",
    "nvenc_tune",
    "resolve_profile",
    "svtav1_chunks",
    "svtav1_preset",
    "x264_preset",
]
