"""Modal.com deployment for cloud-video-converter.

Architecture
------------

::

    client --HTTP--> FastAPI (@modal.asgi_app, CPU) --spawn--> L40S worker(s)
                            |                                     |
                            +--- modal.Dict (job state) <----------+
                            +--- modal.Volume /io <----------------+

* The **web tier** is tiny and CPU-only; it costs nothing while idle. It
  validates requests, streams inputs into the volume, and serves status/file
  downloads out of the shared ``Dict`` and ``Volume``.
* The **worker** is a single L40S by default (three NVENC engines, AV1 +
  H.264) running zero-copy NVDEC -> CUDA scale/tonemap -> NVENC. AV1 jobs use
  ``-split_encode_mode forced`` so one session drives all three engines; H.264
  jobs on multi-GPU containers are cut into keyframe-aligned segments encoded
  in parallel, one per GPU.
* Every hardware path has a software fallback (``libsvtav1`` / ``libx264``), so
  a host without NVENC still produces correct output, only slower.

Deploy::

    uv run modal deploy modal_app.py

Serve with live reload while developing::

    uv run modal serve modal_app.py

One-off conversion from the CLI::

    uv run modal run modal_app.py --url https://example.com/movie.mkv --codec av1

GPU notes
---------
L40S = Ada Lovelace, 3x NVENC + 3x NVDEC, AV1 encode/decode, no session limit.
H100/A100/B200/B300 have **no NVENC engine at all**: the fallback keeps output
correct, but the L40S is roughly an order of magnitude faster here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import modal

from vidconvert import __version__
from vidconvert.api import JobDispatcher, create_app
from vidconvert.engine import IO_ROOT, ConversionError, JobEngine
from vidconvert.gpu import Capabilities, chosen_tier, detect
from vidconvert.models import Codec, ConvertRequest, HdrMode, JobResult, Speed
from vidconvert.probe import ffprobe_args
from vidconvert.storage import HEALTH_KEY, JobStore, ModalDictKV

logger = logging.getLogger(__name__)

APP_NAME = os.environ.get("VIDCONV_APP_NAME", "cloud-video-converter")
GPU_TYPE = os.environ.get("VIDCONV_GPU", "L40S")
#: Two GPUs is the deployment sweet spot: provisioning more than two per
#: container usually costs queue time. Requests can opt into split-encode.
MAX_GPUS = int(os.environ.get("VIDCONV_MAX_GPUS", "2"))
#: Input cap (bytes) enforced by the web tier before a GPU is scheduled.
MAX_INPUT_BYTES = int(os.environ.get("VIDCONV_MAX_INPUT_BYTES", str(20 * 1024**3)))
#: Per-job wall clock before Modal stops the container.
JOB_TIMEOUT_S = int(os.environ.get("VIDCONV_JOB_TIMEOUT", str(6 * 3600)))
#: Web tier request timeout (uploads/ingests can be slow).
HTTP_TIMEOUT_S = int(os.environ.get("VIDCONV_HTTP_TIMEOUT", str(3600)))
#: How long a warm L40S is kept around between jobs.
SCALEDOWN_WINDOW_S = int(os.environ.get("VIDCONV_SCALEDOWN", str(15 * 60)))
MAX_CONTAINERS = int(os.environ.get("VIDCONV_MAX_CONTAINERS", "32"))

#: Pinned FFmpeg: a month-end BtbN GPL build (FFmpeg-Builds keeps those tags).
#: The build links nv-codec-headers for Video Codec SDK 13.1, hence the driver
#: floor below. ``master-latest`` tags are rebuilt daily and can silently move
#: the NVENC SDK beyond what the host driver supports.
FFMPEG_URL = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-12-06-12-40"
    "/ffmpeg-N-129609-g8538c65284-linux64-gpl.tar.xz"
)
FFMPEG_SHA256 = "df9611503f16025cde5faca5dd262fa7e89757756925d50ba2a5980efe5ce639"
#: Minimum host driver for that build's NVENC SDK.
FFMPEG_REQUIRES_DRIVER = (610, 0)

VERSION = __version__

# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "fastapi==0.165.2",
        "httpx==0.29.0",
        "pydantic==2.14.4",
    )
    .add_local_python_source("vidconvert")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "xz-utils", "ca-certificates", "libvulkan1", "vulkan-tools")
    .run_commands(
        f"curl -fsSL -o /tmp/ff.tar.xz {FFMPEG_URL}",
        f"echo '{FFMPEG_SHA256}  /tmp/ff.tar.xz' | sha256sum -c -",
        "mkdir -p /opt/ffmpeg",
        "tar -xJf /tmp/ff.tar.xz -C /opt/ffmpeg --strip-components=1",
        "cp /opt/ffmpeg/bin/ffmpeg /opt/ffmpeg/bin/ffprobe /usr/local/bin/",
        "rm -rf /tmp/ff.tar.xz /opt/ffmpeg",
        # Fail at image build time, not on the first request, if the pinned
        # build is missing anything the pipeline relies on.
        "ffmpeg -hide_banner -encoders | grep -qE 'av1_nvenc|h264_nvenc'",
        "ffmpeg -hide_banner -encoders | grep -q 'libsvtav1'",
        "ffmpeg -hide_banner -filters | grep -q 'scale_cuda'",
        "ffmpeg -hide_banner -filters | grep -q 'libplacebo'",
        "ffmpeg -hide_banner -version | head -1",
    )
    # The NVIDIA container toolkit only injects libnvidia-encode.so /
    # libnvcuvid.so when the ``video`` driver capability is requested. Without
    # this NVENC/NVDEC are listed by ffmpeg but fail at runtime.
    .env(
        {
            "NVIDIA_DRIVER_CAPABILITIES": "compute,video,utility",
            "NVIDIA_VISIBLE_DEVICES": "all",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .uv_pip_install("pydantic==2.14.4", "httpx==0.29.0")
    .add_local_python_source("vidconvert")
)

# ---------------------------------------------------------------------------
# App + shared objects
# ---------------------------------------------------------------------------

app = modal.App(APP_NAME, include_source=False)

io_volume = modal.Volume.from_name("vidconv-io", create_if_missing=True)
jobs_dict = modal.Dict.from_name("vidconv-jobs", create_if_missing=True)


class JobDict(ModalDictKV):
    """``vidconv-jobs`` with an extra time-bucketed ``engine:health`` key.

    The health snapshot is written with a timestamp so a stale entry (e.g. a
    container with an old driver) cannot be mistaken for the current pool.
    """

    async def put(self, key: str, value: Any, *, skip_if_exists: bool = False) -> Any:
        if key == HEALTH_KEY and isinstance(value, dict):
            value = {**value, "ts": time.time()}
        return await super().put(key, value, skip_if_exists=skip_if_exists)


# ---------------------------------------------------------------------------
# Web tier (CPU)
# ---------------------------------------------------------------------------


@app.function(
    image=web_image,
    cpu=1.0,
    memory=2048,
    timeout=HTTP_TIMEOUT_S,
    min_containers=int(os.environ.get("VIDCONV_WEB_MIN", "0")),
    scaledown_window=120,
    volumes={str(IO_ROOT): io_volume},
)
@modal.concurrent(max_inputs=64)
@modal.asgi_app(label="cloud-video-converter")
def web() -> Any:
    """The FastAPI app served at the app's public Modal URL."""
    store = JobStore(JobDict(jobs_dict))
    dispatcher = JobDispatcher(store=store, pool_factory=ConvertPool)
    return create_app(dispatcher)


# ---------------------------------------------------------------------------
# GPU worker
# ---------------------------------------------------------------------------


@app.cls(
    image=gpu_image,
    gpu=f"{GPU_TYPE}:{MAX_GPUS}",
    cpu=8.0,
    memory=32768,
    ephemeral_disk=256 * 1024,  # MiB; 4K masters need room for segments
    timeout=JOB_TIMEOUT_S,
    scaledown_window=SCALEDOWN_WINDOW_S,
    max_containers=MAX_CONTAINERS,
    volumes={str(IO_ROOT): io_volume},
)
class ConvertPool:
    """GPU-backed worker. One method per container pool, reused across jobs."""

    @modal.enter()
    def startup(self) -> None:
        """Probe the container once; every later job reuses the answer."""
        self.caps: Capabilities = detect()
        self.store = JobStore(JobDict(jobs_dict))
        self.engine = JobEngine(self.caps, store=self.store, gpu_count=MAX_GPUS)
        summary = self.caps.summary()
        logger.warning("engine: %s", json.dumps(summary, default=str))
        for note in self.caps.notes:
            logger.warning("engine note: %s", note)
        if not self.caps.nvenc:
            logger.error(
                "NVENC is unavailable in this container: %s. Output stays correct "
                "via %s but runs ~10x slower. Check NVIDIA_DRIVER_CAPABILITIES "
                "includes 'video' and that the host GPU has an NVENC engine.",
                self.caps.nvenc_error or "encoder not listed",
                "libsvtav1/libx264",
            )
        _warn_on_old_driver(self.caps.driver_version)
        asyncio.run(self._publish_health())

    async def _publish_health(self) -> None:
        """Record this container's capabilities for ``GET /v1/health``."""
        health = self.engine_health()
        await self.store.put_health(health)
        logger.warning("published engine health: %s", json.dumps(health, default=str))

    # -- called from the web tier (synchronous, returns immediately) ------
    def spawn_convert(self, job_id: str, request: ConvertRequest, owner: str) -> str:
        call = self.convert.spawn(job_id, request.model_dump(mode="json"), owner)
        return str(call.object_id)

    def engine_health(self) -> dict[str, Any]:
        tiers = chosen_tier(self.caps, [Codec.AV1, Codec.H264])
        return {
            "gpu": self.caps.gpu_name or "none",
            "driver": self.caps.driver_version,
            "ffmpeg": self.caps.ffmpeg_version,
            "nvenc": self.caps.nvenc,
            "zero_copy": self.caps.zero_copy,
            "tiers": tiers,
            "gpus": MAX_GPUS,
            "version": VERSION,
        }

    # -- the actual conversion -------------------------------------------
    @modal.method()
    async def convert(self, job_id: str, payload: dict[str, Any], owner: str) -> JobResult:
        """Run one job; failures are recorded in the store and re-raised."""
        request = ConvertRequest.model_validate(payload)
        started = time.monotonic()
        try:
            result = await self.engine.run(
                request,
                job_id=job_id,
                output_path=IO_ROOT / "out" / f"{job_id}.mp4",
            )
        except ConversionError as exc:
            logger.error("job %s failed: %s\n%s", job_id, exc, exc.log_tail)
            await self.store.put_failure(job_id, error=str(exc), owner=owner)
            raise
        except Exception as exc:
            logger.exception("job %s crashed", job_id)
            await self.store.put_failure(job_id, error=f"{type(exc).__name__}: {exc}", owner=owner)
            raise
        logger.warning(
            "job %s finished in %.1fs: %s %s (%.1f MB, %.1fx realtime)",
            job_id,
            time.monotonic() - started,
            result.encoder,
            result.codec,
            result.output_bytes / 1e6,
            result.speedup,
        )
        return result

    @modal.method()
    async def probe(self, source_key: str) -> dict[str, Any]:  # pragma: no cover - GPU only
        """Probe a volume file in the GPU container (debug/tooling helper)."""
        import asyncio

        from vidconvert.probe import pick_source_info

        proc = await asyncio.create_subprocess_exec(
            "ffprobe",
            *ffprobe_args(str(IO_ROOT / source_key)),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        out, _ = await proc.communicate()
        return pick_source_info(json.loads(out)).model_dump(mode="json")


def _warn_on_old_driver(driver: str) -> None:
    if not driver:
        return
    try:
        major, _, minor = driver.partition(".")
        found = (int(major), int(minor or 0))
    except ValueError:
        return
    if found < FFMPEG_REQUIRES_DRIVER:
        logger.error(
            "host driver %s is older than %d.%d, which this FFmpeg build's NVENC SDK "
            "requires; NVENC may fail to initialise (CPU fallback keeps output correct)",
            driver,
            *FFMPEG_REQUIRES_DRIVER,
        )


# ---------------------------------------------------------------------------
# Local entrypoints
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def convert_file(
    url: str = "",
    key: str = "",
    codec: Codec = Codec.AV1,
    quality: int = 24,
    speed: Speed = Speed.BALANCED,
    height: int = 0,
    hdr: HdrMode = HdrMode.AUTO,
    out: str = "converted.mp4",
) -> None:
    """Convert one video from the command line.

    ``uv run modal run modal_app.py --url https://host/clip.mkv --codec h264``
    """
    if not url and not key:
        raise SystemExit("pass --url <https url> or --key <volume path>")
    request = ConvertRequest(
        source_url=url or None,
        source_key=key or None,
        codec=codec,
        quality=quality,
        speed=speed,
        height=height or None,
        hdr=hdr,
    )
    pool = ConvertPool()
    job_id = f"cli{int(time.time() * 1000):x}"
    result = pool.convert.remote(job_id, request.model_dump(mode="json"), "cli")
    print(json.dumps(result.model_dump(mode="json"), indent=2))
    if result.status != "succeeded":
        raise SystemExit(f"conversion failed: {result.error}")
    target = Path(out) if out else None
    if target is not None:
        with target.open("wb") as handle:
            for chunk in io_volume.read_file(f"out/{job_id}.mp4"):
                handle.write(chunk)
        print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB)")


__all__ = [
    "ConvertPool",
    "app",
    "gpu_image",
    "io_volume",
    "jobs_dict",
    "web",
    "web_image",
]
