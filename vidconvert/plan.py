"""Pure planning: *(source, request, capabilities) -> what ffmpeg should do*.

The planner makes every decision that does not require touching a file: which
tier (GPU zero-copy / striped NVENC / software) to use, where the decode and
tonemap runs, what filter chain to apply, how each audio track is handled, and
how the job is split into independently encoded segments.

Nothing here spawns processes, so the whole decision surface is unit tested.
Output ends up as a :class:`ConversionPlan` consumed by ``ffmpeg_cmd``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from vidconvert.catalog import (
    EncoderSpec,
    QualityProfile,
    Tier,
    nvenc_to_software_quality,
    resolve_profile,
)
from vidconvert.gpu import Capabilities
from vidconvert.models import (
    AudioMode,
    ChannelLayout,
    Codec,
    ConvertRequest,
    HdrMode,
    Rotation,
    SourceInfo,
)

#: MP4-friendly audio codecs we are happy to stream-copy.
COPYABLE_AUDIO = frozenset(
    {"aac", "mp3", "ac3", "eac3", "alac", "flac", "opus", "vorbis", "mp2", "dts", "truehd"}
)
#: Audio codecs that only survive in MP4 behind ``-strict -2`` or with a newer
#: player; each maps to the ``-strict`` value needed by the muxer.
STRICT_AUDIO = {"opus": "-2", "truehd": "-2", "dts": "-2"}
#: Object-audio codecs are never passed through to MP4 (no MP4 mapping exists).
OBJECT_AUDIO = frozenset({"truehd", "mlp", "dts", "dts-hd", "dca"})
#: Track layouts each codec accepts when transcoding.
EAC3_MAX_CHANNELS = 8
AAC_MAX_CHANNELS = 8  # native AAC handles 7.1; only libfdk caps at 5.1
OPUS_MAX_CHANNELS = 2

SEGMENT_MIN_SECONDS = 30.0
SEGMENT_TARGET_SECONDS = 12.0

#: NVDEC can decode these to CUDA frames. Others fall back to CPU decode.
NVDEC_CODECS = frozenset({"h264", "hevc", "av1", "vp9", "mpeg2video", "mpeg4", "vc1", "vp8"})
#: Codecs NVDEC handles at 10-bit with good support.
NVDEC_10BIT_CODECS = frozenset({"hevc", "av1", "vp9"})


class DecodePath(StrEnum):
    """How pixels enter the pipeline."""

    CUDA = "cuda"  # -hwaccel cuda, frames stay on the GPU
    CPU = "cpu"  # software decode, frames in system memory


class HdrAction(StrEnum):
    NONE = "none"
    TONE_MAP_GPU = "tonemap_gpu"
    TONE_MAP_CPU = "tonemap_cpu"
    PASSTHROUGH = "passthrough"


@dataclass(slots=True)
class AudioPlan:
    """How one audio stream is handled. ``stream_index`` is the ffmpeg output
    ordinal (``0:a:0``...), ``source_index`` the absolute input stream index."""

    stream_index: int
    source_index: int
    source_codec: str
    channels: int
    layout: str
    language: str
    action: str = "copy"  # "copy" | "encode"
    encoder: str = ""
    channels_out: int = 0
    bitrate_kbps: int = 0
    strict: str = ""
    note: str = ""

    @property
    def effective_encoder(self) -> str:
        return self.source_codec if self.action == "copy" else self.encoder


@dataclass(slots=True)
class ScaleTarget:
    width: int
    height: int

    @property
    def is_identity(self) -> bool:
        return self.width == 0 and self.height == 0


@dataclass(slots=True)
class ConversionPlan:
    """Everything ffmpeg_cmd needs to render one job."""

    tier: Tier
    profile: QualityProfile
    decode: DecodePath
    hdr: HdrAction
    ten_bit: bool
    scale: ScaleTarget
    rotate: int
    deinterlace: bool
    video_filters: list[str] = field(default_factory=list)
    audio: list[AudioPlan] = field(default_factory=list)
    subtitles: bool = False
    #: Decode/encode on one GPU with ``av1_nvenc -split_encode_mode forced``.
    split_encode: bool = False
    segment_count: int = 1
    #: Resolved timeline cuts, when ``segment_count > 1``.
    segments: list[tuple[float, float]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def encoder(self) -> EncoderSpec:
        return self.profile.encoder


def _even(value: int) -> int:
    """Chroma-friendly even dimension; NVENC requires it for 4:2:0."""
    return int(value) - (int(value) % 2)


def compute_scale(source: SourceInfo, request: ConvertRequest) -> ScaleTarget:
    """Resolve the requested height onto the source's display aspect ratio."""
    in_w = source.width_after_rotation
    in_h = source.height_after_rotation
    if not request.height or in_h <= 0 or in_w <= 0:
        return ScaleTarget(0, 0)
    out_h = _even(request.height)
    if out_h >= in_h:
        # Never upscale by accident: only downscale when asked for less.
        return ScaleTarget(0, 0)
    out_w = _even(round(in_w * (out_h / in_h)))
    return ScaleTarget(max(2, out_w), max(2, out_h))


def normalize_rotation(rotation: int) -> int:
    """Fold a display-matrix rotation into one of 0/90/180/270."""
    return int(round(rotation / 90.0) % 4) * 90


RECOMMENDED_MAX_FPS = 60.0
RECOMMENDED_MAX_SHORT_EDGE = 2160


def effective_fps(source: SourceInfo, request: ConvertRequest) -> float:
    """Output frame rate: the request, else a sane cap for 100+ fps sources.

    A 120 fps source asked for AV1 at the same quality produces ~2x the bits of
    60 fps for a difference almost nobody can see on a TV; capping at 60 keeps
    high-frame-rate sources from ballooning the file.
    """
    if request.fps:
        return request.fps
    if source.fps > RECOMMENDED_MAX_FPS:
        return RECOMMENDED_MAX_FPS
    return source.fps


def check_resolution(source: SourceInfo, request: ConvertRequest) -> str | None:
    """Warn (do not reject) when the plan cannot reach the requested quality.

    Our single-session NVENC AV1/HEVC encoders are capped near 4096x2304 by the
    driver, so 8K inputs are re-encoded at their native size only if that fits.
    """
    short_edge = min(source.width_after_rotation, source.height_after_rotation)
    target = request.height or source.height_after_rotation
    if short_edge > 2304 and target > 2304:
        return (
            f"{source.height_after_rotation}p input exceeds the single-session NVENC "
            "limit (~4096x2304); request height=2160 or lower for reliable encoding"
        )
    return None


def resolve_hdr(source: SourceInfo, request: ConvertRequest, caps: Capabilities) -> HdrAction:
    """Decide whether to tonemap, pass HDR through, or nothing at all."""
    if not source.is_hdr:
        return HdrAction.NONE
    if request.hdr is HdrMode.PASSTHROUGH:
        return HdrAction.PASSTHROUGH
    if request.hdr is HdrMode.TONE_MAP:
        return (
            HdrAction.TONE_MAP_GPU
            if caps.hdr_gpu()
            else (HdrAction.TONE_MAP_CPU if caps.hdr_cpu() else HdrAction.NONE)
        )
    if request.hdr is HdrMode.AUTO:
        if request.codec is Codec.H264:
            # H.264 has no sane HDR story: 8-bit PQ bands badly and High 10 is
            # rejected by most hardware decoders (phones, TVs, browsers). If
            # the client picked H.264 they want a file that plays everywhere,
            # so HDR is tonemapped to SDR unless they explicitly asked to keep
            # it (request.hdr=passthrough, handled above).
            if caps.hdr_gpu():
                return HdrAction.TONE_MAP_GPU
            if caps.hdr_cpu():
                return HdrAction.TONE_MAP_CPU
            return HdrAction.NONE
        # Profile 7/8 carry an HDR10-compatible base layer: NVDEC ignores the
        # RPU, the base layer is what we encode, so passthrough is faithful.
        if source.has_dolby_vision and source.dv_bl_signal_compatibility_id in {1, 6}:
            return HdrAction.PASSTHROUGH
        # Plain HDR10 (PQ) is player-friendly; HLG's system gamma makes a
        # straight passthrough look washed out on SDR displays, so tone map it
        # along with the Dolby Vision profiles that have no HDR10 base layer.
        if source.color_transfer == "smpte2084" and not source.has_dolby_vision:
            return HdrAction.PASSTHROUGH
    if caps.hdr_gpu():
        return HdrAction.TONE_MAP_GPU
    if caps.hdr_cpu():
        return HdrAction.TONE_MAP_CPU
    return HdrAction.NONE


def _decode_path(
    source: SourceInfo,
    *,
    tier: Tier,
    caps: Capabilities,
    hdr: HdrAction,
    deinterlace: bool,
    rotate: int,
) -> DecodePath:
    if tier is Tier.SOFTWARE:
        return DecodePath.CPU
    if "cuda" not in caps.hwaccels:
        return DecodePath.CPU
    if source.video_codec not in NVDEC_CODECS:
        return DecodePath.CPU
    if source.bit_depth > 8 and source.video_codec not in NVDEC_10BIT_CODECS:
        return DecodePath.CPU
    # Dolby Vision profile 5/8 needs the RPU to decode correctly; NVDEC ignores
    # it, so those decode on the CPU (colour is then right before tonemapping).
    if source.has_dolby_vision and source.dv_profile in {5, 8}:
        return DecodePath.CPU
    if hdr in {HdrAction.TONE_MAP_GPU, HdrAction.TONE_MAP_CPU} and not caps.hdr_gpu():
        # CPU tonemapping needs the frames in system memory to run zscale.
        return DecodePath.CPU
    if deinterlace and not caps.has_filter("bwdif_cuda"):
        return DecodePath.CPU
    if rotate and not caps.has_filter("transpose_cuda"):
        # ffmpeg auto-inserts a de-rotation filter on CPU frames; leaving
        # frames on the GPU here would silently drop it.
        return DecodePath.CPU
    return DecodePath.CUDA


def _video_filters(
    source: SourceInfo,
    request: ConvertRequest,
    *,
    tier: Tier,
    decode: DecodePath,
    hdr: HdrAction,
    scale: ScaleTarget,
    rotate: int,
    deinterlace: bool,
    profile: QualityProfile,
) -> list[str]:
    """Assemble the filter chain *in execution order*.

    The CUDA chain never leaves device memory::

        scale_cuda -> [bwdif_cuda] -> [transpose_cuda] -> [fps+format=nv12]
                    -> [hwupload -> libplacebo] (tonemap) -> format=p010le

    ``libplacebo`` runs *after* scaling so tonemapping processes the output
    pixel count rather than the source's, and ``fps`` sits on the device side
    of the chain (it accepts CUDA frames) so nothing forces a hwdownload.

    The CPU chain is ``bwdif``/``transpose``/``scale``/``zscale+tonemap``/
    ``fps``/``format``.
    """
    cuda = decode is DecodePath.CUDA and tier is not Tier.SOFTWARE
    filters: list[str] = []
    fps = effective_fps(source, request)
    resample = bool(fps) and abs(fps - source.fps) > 0.01

    if cuda:
        if not scale.is_identity:
            filters.append(f"scale_cuda={scale.width}:{scale.height}")
        if deinterlace:
            filters.append("bwdif_cuda")
        if rotate:
            filters.append(f"transpose_cuda=dir={_transpose_dir(rotate)}")
        if resample:
            filters += [f"fps=fps={fps:g}", "format=nv12"]
        if hdr is HdrAction.TONE_MAP_GPU:
            # CUDA frames upload straight into Vulkan (derived from the cuda
            # device); libplacebo tonemaps and maps the result back to NV12.
            filters.append(
                "hwupload,libplacebo=tonemapping=bt.2390:colorspace=bt709:"
                "color_primaries=bt709:color_trc=bt709:range=tv:"
                "peak_detect=1:format=yuv420p"
            )
        else:
            # NVENC consumes NV12 / P010 from CUDA memory; planar 10-bit is not
            # accepted, so 10-bit output is always P010.
            out_fmt = "p010le" if profile.pix_fmt.startswith(("p010", "yuv420p10")) else "nv12"
            filters.append(f"format={out_fmt}")
        return filters

    # ---- CPU chain ------------------------------------------------------
    if deinterlace:
        # Only reached when the GPU chain cannot deinterlace (CPU decode or a
        # build without bwdif_cuda); bwdif is CPU-only but pixel-correct.
        filters.append("bwdif=mode=send_frame:parity=auto:deint=all")
    if rotate:
        filters.append(f"transpose={_transpose_dir(rotate)}")
    if not scale.is_identity:
        filters.append(f"scale={scale.width}:{scale.height}")
    if hdr in {HdrAction.TONE_MAP_CPU, HdrAction.TONE_MAP_GPU} and not cuda:
        # GPU tonemapping chosen, but the decode path is CPU (e.g. Dolby Vision
        # profile 5): the frames are already in system memory, so the CPU
        # zscale+tonemap chain is the correct (and only) way to tonemap them.
        filters.append(
            "zscale=t=linear:npl=100,format=gbrpf32le,"
            "zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv"
        )
    if resample:
        filters.append(f"fps=fps={fps:g}")
    filters.append(f"format={profile.pix_fmt}")
    return filters


def _quality_ratio_warning(
    source: SourceInfo, request: ConvertRequest, hdr: HdrAction, scale: ScaleTarget
) -> str | None:
    """Explain the bits-per-pixel ratio when the source is unusually dense.

    A native 4K master at 300 Mbps has ~4x the bits-per-pixel of streaming 4K;
    re-encoding it at the *default* quality halves the file but a quality-focused
    client usually wants ~18-20 for archival transparency. Surfacing the ratio
    lets API clients tune the dial instead of guessing.
    """
    if not source.pixel_rate:
        return None
    out_pixels = (
        scale.width * scale.height
        if not scale.is_identity
        else source.pixel_rate / max(source.fps, 1)
    )
    out_rate = out_pixels * max(effective_fps(source, request), 1.0)
    if out_rate <= 0:
        return None
    source_bpp = source.bit_rate / (source.pixel_rate or 1.0)
    # 0.2 bpp is roughly where "high bitrate" starts: a 4K60 master at 120
    # Mbps, or a 1080p24 Blu-ray remux at 40 Mbps. Below that the default
    # quality dial is already the right choice and a warning would be noise.
    if source_bpp < 0.2:
        return None
    hdr_gain = " (HDR source)" if hdr is not HdrAction.NONE else ""
    width = source.width_after_rotation
    height = source.height_after_rotation
    return (
        f"source is dense{hdr_gain}: {source_bpp:.3f} bits/pixel at "
        f"{width}x{height}@{source.fps:.0f} ({source.bit_rate / 1e6:.0f} Mbps); "
        "quality<24 preserves more of it, quality>30 shrinks it fast"
    )


def _transpose_dir(rotation: int) -> int:
    """ffmpeg transpose ``dir``: 0=cclock90, 1=clock90, 2=cclock180."""
    return {90: 1, 180: 2, 270: 0}.get(rotation % 360, 0)


def _audio_output_layout(codec: str, channels: int, request: ConvertRequest) -> int:
    """Clamp a source channel count to what the target encoder handles."""
    if request.channels is ChannelLayout.STEREO:
        return 2
    if request.channels is ChannelLayout.SURROUND_5_1:
        return min(6, channels)
    limit = {"opus": OPUS_MAX_CHANNELS, "libopus": OPUS_MAX_CHANNELS, "aac": AAC_MAX_CHANNELS}
    return min(channels, limit.get(codec, EAC3_MAX_CHANNELS))


def _as_channels(value: object) -> int:
    return int(value) if isinstance(value, int) and value > 0 else 2


def plan_audio(source: SourceInfo, request: ConvertRequest) -> list[AudioPlan]:
    """Decide copy vs. transcode per audio stream, with MP4-safe layouts."""

    def at(values: Sequence[object], index: int, default: object) -> object:
        return values[index] if index < len(values) else default

    plans: list[AudioPlan] = []
    for index in range(min(len(source.audio_codecs), request.max_audio_streams)):
        codec = source.audio_codecs[index]
        channels = _as_channels(at(source.audio_channels, index, 2))
        layout = str(at(source.audio_layouts, index, "") or "")
        language = str(at(source.audio_languages, index, "") or "")
        # Absolute stream index: first audio is 1 when one video stream leads.
        src_index = index + 1
        plan = AudioPlan(
            stream_index=index,
            source_index=src_index,
            source_codec=codec,
            channels=channels,
            layout=layout,
            language=language,
        )

        forced = request.audio
        downmix = request.channels is not ChannelLayout.PASSTHROUGH
        object_audio = codec in OBJECT_AUDIO or channels > 8

        copyable = (
            forced is AudioMode.COPY
            and not downmix
            and not object_audio
            and codec in COPYABLE_AUDIO
        )
        if copyable:
            plan.action = "copy"
            plan.strict = STRICT_AUDIO.get(codec, "")
            plan.note = "passthrough"
            plans.append(plan)
            continue
        if forced is AudioMode.COPY and object_audio:
            # e.g. TrueHD/Atmos: no MP4 mapping; fold to E-AC-3 5.1/7.1.
            plan.note = f"{codec} has no MP4 mapping; deriving E-AC-3"
        plans.append(plan)

        target = _choose_audio_encoder(forced, codec)
        out_channels = _audio_output_layout(target, channels, request)
        plan.action = "encode"
        plan.encoder = target
        plan.channels_out = out_channels
        plan.bitrate_kbps = request.audio_bitrate_kbps
        plan.strict = STRICT_AUDIO.get(target, "")
        if not plan.note:
            plan.note = f"{codec} -> {target}"
    return plans


def _choose_audio_encoder(mode: AudioMode, source_codec: str) -> str:
    if mode is AudioMode.EAC3:
        return "eac3"
    if mode is AudioMode.AAC:
        return "aac"
    if mode is AudioMode.OPUS:
        return "libopus"
    # AUTO-ish default for copy-mode streams that cannot be copied.
    return "aac" if source_codec in {"aac", "mp3", "opus", "vorbis"} else "eac3"


def _count_multi_gpus(request: ConvertRequest) -> int:
    """Number of L40S GPUs the worker reserved for this request.

    Two is the deployment sweet spot (provisioning more than two usually costs
    queue time), so ``multi_gpu`` opts into up to four for split-encode.
    """
    return 4 if request.multi_gpu else 2


def plan_segments(
    source: SourceInfo,
    *,
    tier: Tier,
    gpu_count: int,
    duration: float | None = None,
) -> tuple[int, list[tuple[float, float]]]:
    """Return ``(segment_count, [(start, end), ...])``.

    The job is cut only when it is long enough to earn back process start-up
    costs and when the encoder actually parallelises:

    * ``SOFTWARE``: one libsvtav1 process already uses every core.
    * ``GPU`` on one GPU: one NVENC session saturates that engine.
    * ``GPU`` on N GPUs: N parallel sessions, one per GPU.
    * ``HYBRID``: split across ``gpu_count`` x 3 NVENC engines via
      ``-split_encode_mode forced``.
    """
    total = duration if duration is not None else source.duration
    if total and total < SEGMENT_MIN_SECONDS:
        return 1, [(0.0, total)]
    if tier is Tier.SOFTWARE:
        return 1, [(0.0, total)]

    # Three NVENC engines per L40S; a HYBRID job can fill every one of them.
    sessions = max(1, gpu_count) if tier is Tier.GPU else max(1, gpu_count * 3)

    if sessions < 2:
        return 1, [(0.0, total)]
    if not total:
        # Unknown duration: let the single segment handle it.
        return 1, [(0.0, total)]

    # One segment per parallel session is the sweet spot: segments are GOP
    # independent, so more of them means more IDRs and a slightly larger file
    # for no throughput gain (each session is already busy).
    desired = sessions
    length = total / desired
    if length < SEGMENT_TARGET_SECONDS:
        length = SEGMENT_TARGET_SECONDS
        desired = max(1, min(sessions, int(total // length)))
    if desired < 2:
        return 1, [(0.0, total)]
    bounds: list[tuple[float, float]] = []
    cursor = 0.0
    for i in range(desired):
        start = cursor
        end = total if i == desired - 1 else min(total, start + length)
        if end - start < 1.0:
            # Fold a sliver into the previous segment.
            if bounds:
                prev_start, _ = bounds[-1]
                bounds[-1] = (prev_start, total)
            else:
                bounds.append((0.0, total))
            break
        bounds.append((round(start, 3), round(end, 3)))
        cursor = end
    return len(bounds), bounds


def ten_bit_out(source: SourceInfo, hdr: HdrAction) -> bool:
    """10-bit output only when the pipeline actually carries >8 bits.

    That is: HDR kept as HDR (passthrough, or left untouched because this build
    has no tone mapper) from a 10-bit source. Tonemapped SDR and plain SDR are
    8-bit, where yuv420p is both smaller and faster for every encoder here.
    """
    if hdr is HdrAction.TONE_MAP_GPU or hdr is HdrAction.TONE_MAP_CPU:
        return False
    keeps_hdr = hdr is HdrAction.PASSTHROUGH or (hdr is HdrAction.NONE and source.is_hdr)
    return keeps_hdr and source.bit_depth > 8


def build_plan(
    source: SourceInfo,
    request: ConvertRequest,
    caps: Capabilities,
    *,
    gpu_count: int = 1,
    duration: float | None = None,
) -> ConversionPlan:
    """The single entry point: decide everything for one conversion."""
    warnings: list[str] = []
    codec = request.codec

    # ---- tier selection with explicit fallbacks -------------------------
    if caps.can_tier_gpu(codec):
        tier = Tier.GPU
    elif codec is Codec.AV1 and caps.av1_nvenc and caps.zero_copy:
        tier = Tier.HYBRID
    elif (codec is Codec.AV1 and caps.svt_av1) or (
        codec is Codec.H264 and caps.has_encoder("libx264")
    ):
        tier = Tier.SOFTWARE
    else:
        raise RuntimeError(
            f"no encoder available for {codec.value} (nvenc={caps.nvenc}, svt-av1={caps.svt_av1})"
        )

    # ---- HDR, geometry, decode ------------------------------------------
    hdr = resolve_hdr(source, request, caps)
    scale = compute_scale(source, request)
    short_edge_warning = check_resolution(source, request)
    rotate = normalize_rotation(source.rotation) if request.rotation is Rotation.AUTO else 0
    if rotate and request.rotation is Rotation.AUTO:
        warnings.append(f"applying {rotate} degree display rotation")
    deinterlace = request.deinterlace == "auto" and source.is_interlaced
    decode = _decode_path(
        source,
        tier=tier,
        caps=caps,
        hdr=hdr,
        deinterlace=deinterlace,
        rotate=rotate,
    )
    if source.fps > RECOMMENDED_MAX_FPS and not request.fps:
        warnings.append(f"{source.fps:.0f} fps source capped to {RECOMMENDED_MAX_FPS:.0f} fps")
    if short_edge_warning:
        warnings.append(short_edge_warning)
    if tier is not Tier.SOFTWARE and decode is DecodePath.CPU:
        warnings.append("CPU decode (NVDEC cannot take this stream); encode stays on NVENC")

    # 10-bit is carried only when the pipeline actually moves >8 bits: HDR
    # passed through to AV1 (Main is 10-bit-capable) or, on an explicit
    # passthrough request, to H.264 High 10. Tonemapped SDR is 8-bit.
    ten_bit = ten_bit_out(source, hdr)
    if hdr is HdrAction.TONE_MAP_GPU and decode is DecodePath.CPU:
        # CPU tonemap emits 8-bit BT.709 even if the GPU was the requested path.
        ten_bit = False
    if hdr is HdrAction.PASSTHROUGH and codec is Codec.H264 and ten_bit:
        warnings.append(
            "HDR passthrough to H.264 uses High 10, which some hardware decoders "
            "(phones, TVs, browsers) cannot play; ask for hdr=auto or tone_map "
            "for a universally playable SDR file"
        )
    elif hdr is HdrAction.PASSTHROUGH and codec is Codec.H264:
        warnings.append("8-bit HDR source passed through to H.264 with BT.2020/PQ tags")
    if hdr is not HdrAction.PASSTHROUGH and source.is_hdr and not ten_bit:
        warnings.append("HDR source is being converted to 8-bit SDR")
    if hdr is HdrAction.TONE_MAP_CPU:
        warnings.append("libplacebo unavailable; HDR tonemap on the CPU (zscale)")

    # ---- profile ---------------------------------------------------------
    quality = request.quality
    if tier is Tier.SOFTWARE:
        quality = nvenc_to_software_quality(quality)
    ratio_warning = _quality_ratio_warning(source, request, hdr, scale)
    if ratio_warning:
        warnings.append(ratio_warning)
    profile = resolve_profile(
        codec=codec,
        speed=request.speed,
        quality=quality,
        tier=tier,
        max_bitrate_kbps=request.max_bitrate_kbps,
        ten_bit=ten_bit,
    )
    if profile.profile == "high10":
        warnings.append("10-bit H.264 output: wide-device support is limited")

    filters = _video_filters(
        source,
        request,
        tier=tier,
        decode=decode,
        hdr=hdr,
        scale=scale,
        rotate=rotate,
        deinterlace=deinterlace,
        profile=profile,
    )

    audio = plan_audio(source, request)
    subtitles = not request.strip_subtitles and source.subtitle_count > 0

    gpus = min(max(gpu_count, _count_multi_gpus(request) if request.multi_gpu else gpu_count), 8)
    if gpus > 2:
        warnings.append("multi_gpu enabled: >2 GPUs may wait longer for capacity")
    # Split-frame encoding is NVENC AV1-only: the driver stripes each frame
    # across every NVENC engine on the reserved GPUs (3 on an L40S). It needs
    # no segmentation and works with a single GPU, so it is on for every AV1
    # NVENC job; H.264/HEVC cannot be split this way.
    split_encode = tier in {Tier.GPU, Tier.HYBRID} and codec is Codec.AV1 and caps.av1_nvenc
    # Split-frame encoding already keeps every NVENC engine busy on every
    # reserved GPU, so those jobs are never segmented: one session, no extra
    # keyframes, no extra VRAM. Everything else follows the tier rules.
    segment_count, segment_bounds = plan_segments(
        source,
        tier=tier,
        gpu_count=0 if split_encode else gpus,
        duration=duration,
    )
    if segment_count == 1 and tier is Tier.HYBRID and gpus == 1:
        # A single L40S still has three NVENC engines: striping across them
        # needs no segments and no extra memory.
        split_encode = True

    return ConversionPlan(
        tier=tier,
        profile=profile,
        decode=decode,
        hdr=hdr,
        ten_bit=ten_bit,
        scale=scale,
        rotate=rotate,
        deinterlace=deinterlace,
        video_filters=filters,
        audio=audio,
        subtitles=subtitles,
        split_encode=split_encode,
        segment_count=segment_count,
        segments=segment_bounds,
        warnings=warnings,
    )


def segment_specs(plan: ConversionPlan, source: SourceInfo) -> list[tuple[float, float]]:
    """Timeline cuts for the plan; recomputed when the plan carries none."""
    if plan.segments:
        return plan.segments
    return plan_segments(source, tier=plan.tier, gpu_count=1)[1]


def describe(plan: ConversionPlan) -> dict[str, object]:
    """Compact, JSON-safe rendering for logs and ``/health``-style output."""
    return {
        "tier": plan.tier.value,
        "encoder": plan.encoder.name,
        "codec": plan.profile.codec.value,
        "decode": plan.decode.value,
        "hdr": plan.hdr.value,
        "ten_bit": plan.ten_bit,
        "scale": [plan.scale.width, plan.scale.height] if not plan.scale.is_identity else None,
        "quality": plan.profile.quality,
        "speed": plan.profile.speed.value,
        "split_encode": plan.split_encode,
        "segments": plan.segment_count,
        "audio": [
            {
                "index": a.stream_index,
                "action": a.action,
                "codec": a.encoder or a.source_codec,
                "channels": a.channels_out or a.channels,
            }
            for a in plan.audio
        ],
        "warnings": plan.warnings,
    }


__all__ = [
    "AudioPlan",
    "ConversionPlan",
    "DecodePath",
    "HdrAction",
    "ScaleTarget",
    "build_plan",
    "check_resolution",
    "compute_scale",
    "describe",
    "effective_fps",
    "normalize_rotation",
    "plan_audio",
    "plan_segments",
    "resolve_hdr",
]
