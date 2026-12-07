"""Typed request/response models shared by the web tier and GPU workers.

The models are plain pydantic v2 so they can be imported by the CPU-only web
container and by tests.  A few conversions are expressed as pydantic
``field_validator``s so a bad request is rejected by FastAPI with a 422 before
any GPU time is billed.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Codec(StrEnum):
    """Output codecs a client can ask for."""

    H264 = "h264"
    AV1 = "av1"


class Speed(StrEnum):
    """Human friendly speed/quality dial.

    ``fast``   - lowest latency; NVENC ``p3`` / x264 ``veryfast`` / SVT-AV1 ``10``.
    ``balanced`` - the default; NVENC ``p5``, SVT-AV1 ``8``.
    ``quality``  - NVENC ``p7`` + ``uhq`` tuning, SVT-AV1 ``4``.
    """

    FAST = "fast"
    BALANCED = "balanced"
    QUALITY = "quality"


class Rotation(StrEnum):
    """Honor the source rotation matrix instead of dropping it."""

    AUTO = "auto"
    IGNORE = "ignore"


class AudioMode(StrEnum):
    """How audio is carried into the output MP4.

    ``copy``    - passthrough when the codec is MP4-friendly *and* the channel
                  layout fits the target codec, otherwise transcode.
    ``eac3``    - always E-AC-3 (up to 7.1), the best multichannel MP4 codec
                  available in a stock FFmpeg build.
    ``aac``     - always AAC-LC (mono/stereo) or E-AC-3 (multichannel, since
                  ``libfdk_aac`` is not in GPL builds).
    ``opus``    - Opus (stereo max) in MP4; ``-strict -2`` is applied for you.
    """

    COPY = "copy"
    EAC3 = "eac3"
    AAC = "aac"
    OPUS = "opus"


class ChannelLayout(StrEnum):
    """Output speaker layout. Spatial/Atmos sources are folded down by ``pan``."""

    PASSTHROUGH = "pass"
    STEREO = "stereo"
    SURROUND_5_1 = "5.1"


class HdrMode(StrEnum):
    """What to do with HDR / Dolby Vision sources.

    ``tone_map`` - tonemap to SDR BT.709 (libplacebo on the GPU, CPU fallback).
    ``passthrough`` - keep HDR10 metadata (PQ only; Dolby Vision RPU is dropped
                   because NVENC cannot emit it). 10-bit output.
    ``auto`` - tone map Dolby Vision and HLG, pass PQ HDR10 through.
    """

    TONE_MAP = "tone_map"
    PASSTHROUGH = "passthrough"
    AUTO = "auto"


class Container(StrEnum):
    """Output container. Only MP4 is accepted by default (see settings)."""

    MP4 = "mp4"


_LikeCodec = Literal["h264", "av1"]


class ConvertRequest(BaseModel):
    """Body of ``POST /v1/convert``.

    Exactly one of ``source_url`` / ``source_key`` must be given.  The result is
    a converted MP4 written to the mounted volume; ``GET /v1/jobs/{id}/file``
    streams it back (or ``download_url`` points at your S3 presigned URL when a
    ``VIDCONV_S3_*`` secret is configured).
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    # -- where the bytes come from -----------------------------------------
    source_url: Annotated[str | None, Field(description="http(s) URL to fetch the input from")] = (
        None
    )
    source_key: Annotated[
        str | None, Field(description="Path inside the vidconv-io volume, e.g. in/movie.mkv")
    ] = None

    # -- what to produce ----------------------------------------------------
    codec: Annotated[Codec, Field(description="Requested output video codec")] = Codec.AV1
    speed: Annotated[Speed, Field(description="Speed/quality dial")] = Speed.BALANCED
    quality: Annotated[
        int,
        Field(
            ge=1,
            le=51,
            description=(
                "Quality level on an x264-style CRF scale (lower = better). "
                "Mapped natively to NVENC CQ and SVT-AV1/x264 CRF. Default 24."
            ),
        ),
    ] = 24
    max_bitrate_kbps: Annotated[
        int | None,
        Field(ge=100, le=800_000, description="Optional VBV ceiling in kbit/s"),
    ] = None
    height: Annotated[
        int | None,
        Field(ge=144, le=4320, description="Optional output height; width keeps the aspect ratio"),
    ] = None
    fps: Annotated[
        float | None,
        Field(gt=0, le=240, description="Optional output frame rate (e.g. 60)"),
    ] = None
    deinterlace: Annotated[
        Literal["auto", "off"], Field(description="Deinterlace interlaced sources with bwdif")
    ] = "auto"
    rotation: Annotated[Rotation, Field(description="Honor the source rotation matrix")] = (
        Rotation.AUTO
    )
    hdr: Annotated[HdrMode, Field(description="HDR / Dolby Vision policy")] = HdrMode.AUTO

    # -- audio --------------------------------------------------------------
    audio: Annotated[AudioMode, Field(description="Audio handling")] = AudioMode.COPY
    audio_bitrate_kbps: Annotated[
        int, Field(ge=64, le=1024, description="Per-stream audio bitrate when transcoding")
    ] = 256
    channels: Annotated[
        ChannelLayout, Field(description="Downmix policy for spatial / multichannel audio")
    ] = ChannelLayout.PASSTHROUGH
    max_audio_streams: Annotated[
        int, Field(ge=0, le=16, description="Keep at most this many audio tracks (0 = drop audio)")
    ] = 4

    # -- subtitles / container ---------------------------------------------
    strip_subtitles: Annotated[
        bool, Field(description="Drop subtitle tracks (MP4 gets mov_text when kept)")
    ] = False
    faststart: Annotated[
        bool, Field(description="+faststart so the MP4 streams before it fully downloads")
    ] = True

    # -- engine -------------------------------------------------------------
    multi_gpu: Annotated[
        bool,
        Field(
            description=(
                "Dev-only: allow >2 GPUs (provisioning >2 reduces available capacity). "
                "When enabled the pipeline can run split-encode on all NVENC engines."
            ),
        ),
    ] = False

    # -- delivery -----------------------------------------------------------
    callback_url: Annotated[
        str | None, Field(description="Optional webhook POSTed when the job finishes")
    ] = None

    _SOURCE_FIELDS = ("source_url", "source_key")

    @field_validator("source_url")
    @classmethod
    def _validate_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.lower().startswith(("http://", "https://")):
            raise ValueError("source_url must be an http(s) URL or use source_key")
        return value

    @field_validator("source_key")
    @classmethod
    def _validate_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lstrip("/")
        if ".." in cleaned.split("/"):
            raise ValueError("source_key must stay inside the volume")
        return cleaned

    @field_validator("callback_url")
    @classmethod
    def _validate_callback(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.lower().startswith(("http://", "https://")):
            raise ValueError("callback_url must be an absolute http(s) URL")
        return value

    @model_validator(mode="after")
    def _exactly_one_source(self) -> ConvertRequest:
        given = [f for f in self._SOURCE_FIELDS if getattr(self, f)]
        if len(given) != 1:
            raise ValueError("provide exactly one of source_url / source_key")
        return self


class SourceInfo(BaseModel):
    """Everything the planner needs to know about an input file."""

    model_config = ConfigDict(extra="ignore")

    duration: float = 0.0
    format_name: str = ""
    size_bytes: int = 0
    bit_rate: int = 0

    video_codec: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    nb_frames: int | None = None
    pix_fmt: str = ""
    bit_depth: int = 8
    profile: str = ""
    level: int = 0
    field_order: str = "progressive"
    rotation: int = 0

    color_primaries: str = ""
    color_transfer: str = ""
    color_space: str = ""
    color_range: str = ""

    has_dolby_vision: bool = False
    dv_profile: int | None = None
    dv_bl_signal_compatibility_id: int | None = None

    #: ``aac``, ``truehd``, ``eac3`` ... for the first audio stream, if any.
    audio_codecs: list[str] = Field(default_factory=list)
    audio_channels: list[int] = Field(default_factory=list)
    audio_layouts: list[str] = Field(default_factory=list)
    audio_languages: list[str] = Field(default_factory=list)
    audio_is_spatial: bool = False
    audio_is_atmos: bool = False
    subtitle_count: int = 0

    @property
    def has_dynamic_hdr(self) -> bool:
        """HDR10+ / Dolby Vision style metadata."""
        return self.has_dolby_vision

    @property
    def has_static_hdr(self) -> bool:
        """PQ or HLG transfer without dynamic metadata."""
        return self.color_transfer in {"smpte2084", "arib-std-b67"}

    @property
    def is_hdr(self) -> bool:
        return self.has_dynamic_hdr or self.has_static_hdr

    @property
    def is_interlaced(self) -> bool:
        return self.field_order not in {"", "progressive", "unknown"}

    @property
    def width_after_rotation(self) -> int:
        """Display width: swapped when the file carries a 90/270 rotation."""
        if self.rotation % 180 == 90:
            return self.height
        return self.width

    @property
    def height_after_rotation(self) -> int:
        if self.rotation % 180 == 90:
            return self.width
        return self.height

    @property
    def pixel_rate(self) -> float:
        """Pixels per second; the cost driver for every encoder here."""
        return float(self.width_after_rotation * self.height_after_rotation) * max(self.fps, 1.0)


class StageRecord(BaseModel):
    """Timing for one pipeline stage, surfaced in the job result."""

    name: str
    seconds: float
    detail: str = ""


class JobResult(BaseModel):
    """What a worker returns to the poller."""

    job_id: str
    status: Literal["succeeded", "failed"]
    output_key: str | None = None
    output_bytes: int = 0
    duration_seconds: float = 0.0
    codec: str = ""
    encoder: str = ""
    scaled: bool = False
    speedup: float = 0.0
    wall_seconds: float = 0.0
    download_url: str | None = None
    engine: str = ""
    download_url_error: str | None = None
    stages: list[StageRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class JobError(BaseModel):
    """Returned by ``GET /v1/jobs/{id}`` once a job has failed."""

    status: Literal["failed"] = "failed"
    error: str
    job_id: str


class JobStatus(BaseModel):
    """Returned by ``GET /v1/jobs/{id}`` while (or after) polling."""

    job_id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    elapsed_seconds: float = 0.0
    result: JobResult | None = None
    error: str | None = None


class SourceSummary(BaseModel):
    """Probe information exposed on ``GET /v1/jobs/{id}/source``."""

    video_codec: str
    width: int
    height: int
    fps: float
    bit_depth: int
    duration: float
    bit_rate: int
    is_hdr: bool
    is_dolby_vision: bool
    is_interlaced: bool
    audio_streams: int
    pixel_rate: float


class HealthResponse(BaseModel):
    """``GET /v1/health``."""

    status: Literal["ok"]
    version: str
    gpu: str | None = None
    engine: str | None = None
    av1_tier: str | None = None
    h264_tier: str | None = None
    ffmpeg: str | None = None
    max_input_bytes: int = 0
    multi_gpu_enabled: bool = False
