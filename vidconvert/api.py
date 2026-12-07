"""FastAPI application served by Modal's ``@modal.asgi_app``.

The web tier is CPU-only and cheap: it validates requests, streams inputs into
the ``vidconv-io`` volume, spawns a GPU worker, and serves status and file
downloads out of the Modal ``Dict`` + ``Volume``. No GPU is scheduled until a
request actually needs one.

Endpoints
---------
``POST /v1/convert``             submit a conversion (202 + job id)
``POST /v1/convert/sync``        submit and wait (scripts; blocks a poll loop)
``GET  /v1/jobs/{job_id}``       queued / running / succeeded / failed
``GET  /v1/jobs/{job_id}/file``  download the MP4 (HTTP Range supported)
``GET  /v1/jobs/{job_id}/source`` probe details for the input
``GET  /v1/health``              engine capabilities of the GPU pool
``GET  /docs``                   OpenAPI UI
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import secrets
import time
from pathlib import Path
from typing import Annotated, Any, Protocol

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
)
from fastapi.responses import FileResponse, JSONResponse, Response

from vidconvert import __version__
from vidconvert.models import (
    ConvertRequest,
    HealthResponse,
    JobResult,
    JobStatus,
    SourceSummary,
)
from vidconvert.storage import OUTPUT_PREFIX, JobStore, MemoryKV

logger = logging.getLogger(__name__)

#: Mount point of the shared volume inside every container.
IO_ROOT = Path("/io")
MAX_INPUT_BYTES = 20 * 1024**3
JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
CHUNK = 1024 * 256


class WorkerPool(Protocol):
    """GPU-side functions, implemented by ``ConvertPool`` in ``modal_app``."""

    def spawn_convert(self, job_id: str, request: ConvertRequest, owner: str) -> str: ...

    def engine_health(self) -> dict[str, Any]: ...


class WorkerPoolFactory(Protocol):
    def __call__(self) -> WorkerPool: ...


def validate_job_id(job_id: str) -> str:
    """Reject anything that is not a plain token (defence in depth for paths)."""
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="job not found")
    return job_id


def _suffix_for(url: str) -> str:
    """Keep the input's extension so ffprobe's demuxer detection stays easy."""
    path = url.split("?", 1)[0].rstrip("/")
    suffix = Path(path).suffix.lower()
    if suffix and len(suffix) <= 8 and re.fullmatch(r"\.[a-z0-9]+", suffix):
        return suffix
    return ".bin"


async def download_to_path(
    url: str, target: Path, *, max_bytes: int, timeout_s: float = 600.0
) -> int:
    """Stream an HTTP(S) input to ``target`` without buffering it in memory."""
    import httpx

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    size = 0
    timeout = httpx.Timeout(connect=15.0, read=timeout_s, write=120.0, pool=15.0)
    limits = httpx.Limits(max_connections=4, max_keepalive_connections=2)
    try:
        async with (
            httpx.AsyncClient(timeout=timeout, limits=limits, follow_redirects=True) as client,
            client.stream("GET", url) as response,
        ):
            if response.status_code >= 400:
                raise HTTPException(
                    status_code=400,
                    detail=f"source_url returned HTTP {response.status_code}",
                )
            length = int(response.headers.get("content-length") or 0)
            if length and length > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"input is {length / 1e9:.1f} GB; the limit is {max_bytes / 1e9:.0f} GB",
                )
            with partial.open("wb") as handle:
                async for chunk in response.aiter_bytes(CHUNK):
                    size += len(chunk)
                    if size > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"input exceeds the {max_bytes / 1e9:.0f} GB limit",
                        )
                    handle.write(chunk)
    except httpx.HTTPError as exc:
        partial.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"source fetch failed: {exc}") from exc
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(target)
    return size


class JobDispatcher:
    """Owns job ids, the shared store, and the GPU function references."""

    def __init__(
        self,
        *,
        store: JobStore | None = None,
        pool_factory: WorkerPoolFactory | None = None,
        io_root: Path = IO_ROOT,
        max_input_bytes: int = MAX_INPUT_BYTES,
        download_timeout_s: float = 600.0,
        keep_jobs_s: float = 24 * 3600,
    ) -> None:
        self._store = store
        self._pool_factory = pool_factory
        self._pool: WorkerPool | None = None
        self.io_root = io_root
        self.max_input_bytes = max_input_bytes
        self.download_timeout_s = download_timeout_s
        self.keep_jobs_s = keep_jobs_s

    # -- lazily resolved singletons (module import needs no Modal client) --
    @property
    def store(self) -> JobStore:
        if self._store is None:
            self._store = _connect_store()
        return self._store

    @property
    def pool(self) -> WorkerPool:
        if self._pool is None:
            factory = self._pool_factory or _connect_pool
            self._pool = factory()
        return self._pool

    # -- submission ------------------------------------------------------
    @staticmethod
    def new_job_id() -> str:
        return secrets.token_urlsafe(18).replace("/", "_").replace("+", "-")

    async def submit(
        self,
        payload: ConvertRequest,
        *,
        owner: str,
        background: BackgroundTasks | None = None,
    ) -> str:
        job_id = self.new_job_id()
        await self.store.mark_queued(job_id, owner=owner, started=time.time())
        if payload.source_url is not None:
            # Streaming the source into the volume from the web tier (rather
            # than the GPU worker) keeps expensive GPU time off the upload and
            # makes a retry of a slow download independent of the GPU pool.
            if background is not None:
                background.add_task(self._ingest, job_id, payload, owner)
            else:
                await self._ingest(job_id, payload, owner)
        else:
            await asyncio.to_thread(self.pool.spawn_convert, job_id, payload, owner)
        return job_id

    async def _ingest(self, job_id: str, payload: ConvertRequest, owner: str = "") -> None:
        """Download ``source_url`` into the volume, then spawn the worker."""
        url = payload.source_url
        assert url is not None
        target = self.io_root / "in" / f"{job_id}{_suffix_for(url)}"
        try:
            await download_to_path(
                url, target, max_bytes=self.max_input_bytes, timeout_s=self.download_timeout_s
            )
        except HTTPException as exc:
            await self.store.put_failure(job_id, error=str(exc.detail))
            return
        except Exception as exc:
            logger.exception("ingest failed for %s", job_id)
            await self.store.put_failure(job_id, error=f"input download failed: {exc}")
            return
        await self.store.mark_running(job_id, started=time.time())
        updated = payload.model_copy(update={"source_url": None, "source_key": f"in/{target.name}"})
        await asyncio.to_thread(self.pool.spawn_convert, job_id, updated, owner)

    # -- status ----------------------------------------------------------
    async def status(self, job_id: str) -> JobStatus:
        record = await self.store.get_record(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"job {job_id} not found")
        state = record.get("status")
        if state == "failed":
            return JobStatus(job_id=job_id, status="failed", error=str(record.get("error", "")))
        if "result" in record or state == "succeeded":
            result = JobResult.model_validate(record)
            return JobStatus(job_id=job_id, status="succeeded", result=result)
        started = float(record.get("started") or time.time())
        return JobStatus(
            job_id=job_id,
            status="running" if state == "running" else "queued",
            elapsed_seconds=round(max(0.0, time.time() - started), 1),
        )

    async def source_summary(self, job_id: str) -> SourceSummary:
        source = await self.store.get_source(job_id)
        if source is None:
            raise HTTPException(status_code=404, detail=f"source for {job_id} not found")
        return SourceSummary(
            video_codec=source.video_codec,
            width=source.width,
            height=source.height,
            fps=round(source.fps, 3),
            bit_depth=source.bit_depth,
            duration=source.duration,
            bit_rate=source.bit_rate,
            is_hdr=source.is_hdr,
            is_dolby_vision=source.has_dolby_vision,
            is_interlaced=source.is_interlaced,
            audio_streams=len(source.audio_codecs),
            pixel_rate=source.pixel_rate,
        )

    # -- files -----------------------------------------------------------
    def output_path(self, job_id: str) -> Path:
        return self.io_root / OUTPUT_PREFIX / f"{job_id}.mp4"

    async def file_response(self, job_id: str) -> Response:
        status = await self.status(job_id)
        if status.status != "succeeded":
            raise HTTPException(status_code=409, detail=f"job is {status.status}")
        path = self.output_path(job_id)
        if not await asyncio.to_thread(path.exists):
            raise HTTPException(
                status_code=410,
                detail="output expired or was never written; resubmit the job",
            )
        return FileResponse(
            path,
            media_type="video/mp4",
            filename=f"{job_id}.mp4",
            headers={"Cache-Control": "private, max-age=3600"},
        )


def _connect_store() -> JobStore:
    """Resolve the shared modal.Dict lazily, inside a container."""
    import modal

    return JobStore.from_modal(modal.Dict.from_name("vidconv-jobs", create_if_missing=True))


def _connect_pool() -> WorkerPool:
    """Resolve the deployed GPU worker by name, inside a container."""
    from modal_app import ConvertPool

    return ConvertPool()


def verify_api_key(
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
) -> str:
    """Optional bearer-token auth, active only when ``VIDCONV_API_KEY`` is set.

    Returns the caller's identity for retention/quota accounting;
    ``"anonymous"`` when auth is disabled.
    """
    expected = os.environ.get("VIDCONV_API_KEY", "")
    token = x_api_key or ""
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not expected:
        return "anonymous"
    if not secrets.compare_digest(token, expected):
        raise HTTPException(
            status_code=401,
            detail="missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return f"key:{secrets.token_hex(6)}"


def build_openapi_extras() -> dict[str, Any]:
    """Shared examples for the OpenAPI docs."""
    return {
        "av1_archive": {
            "summary": "Dolby Vision HEVC -> AV1 (tonemapped, 4.5 Mbps)",
            "value": {
                "source_url": "https://example.com/dune-remux.mkv",
                "codec": "av1",
                "quality": 20,
                "speed": "balanced",
                "height": 2160,
                "max_bitrate_kbps": 4500,
                "audio": "copy",
            },
        },
        "h264_compatible": {
            "summary": "High-bitrate H.264 -> H.264 for old devices",
            "value": {
                "source_key": "in/clip.mp4",
                "codec": "h264",
                "quality": 24,
                "height": 1080,
                "channels": "stereo",
            },
        },
    }


def create_app(dispatcher: JobDispatcher | None = None) -> FastAPI:
    """Build the ASGI app. ``dispatcher`` is injectable for tests."""
    app = FastAPI(
        title="cloud-video-converter",
        version=__version__,
        description=(
            "Ultra-fast AV1 / H.264 MP4 conversion on Modal.com L40S GPUs: "
            "zero-copy NVDEC -> CUDA scale/tonemap -> NVENC, split across every "
            "NVENC engine on the card."
        ),
        contact={"name": "ranleak", "url": "https://github.com/ranleak/cloud-video-converter"},
        license_info={"name": "MIT"},
        openapi_url="/openapi.json",
        docs_url="/docs",
    )
    state = dispatcher or JobDispatcher()
    app.state.dispatcher = state
    #: Keep a background-task registry so tests can await in-flight ingests.
    background: set[asyncio.Task[Any]] = set()
    app.state.background = background

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=getattr(exc, "headers", None),
        )

    @app.get("/", include_in_schema=False)
    async def index() -> dict[str, Any]:
        return {
            "name": "cloud-video-converter",
            "version": __version__,
            "docs": "/docs",
            "endpoints": [
                "POST /v1/convert",
                "POST /v1/convert/sync",
                "GET /v1/jobs/{job_id}",
                "GET /v1/jobs/{job_id}/file",
                "GET /v1/jobs/{job_id}/source",
                "GET /v1/health",
            ],
        }

    @app.get("/v1/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        try:
            engine = await asyncio.to_thread(state.pool.engine_health)
        except Exception as exc:
            logger.warning("engine health check failed: %s", exc)
            engine = {}
        tiers = engine.get("tiers") or {}
        return HealthResponse(
            status="ok",
            version=__version__,
            gpu=engine.get("gpu"),
            engine="nvenc" if engine.get("nvenc") else "cpu",
            av1_tier=tiers.get("av1"),
            h264_tier=tiers.get("h264"),
            ffmpeg=engine.get("ffmpeg"),
            max_input_bytes=state.max_input_bytes,
            multi_gpu_enabled=int(engine.get("gpus", 1) or 1) > 1,
        )

    @app.post(
        "/v1/convert",
        status_code=202,
        openapi_extra={
            "requestBody": {"content": {"application/json": {"examples": build_openapi_extras()}}}
        },
    )
    async def convert(
        payload: ConvertRequest,
        background: BackgroundTasks,
        owner: Annotated[str, Depends(verify_api_key)],
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> dict[str, Any]:
        if idempotency_key:
            existing = await state.store.get_idempotent(owner, idempotency_key)
            if existing:
                status = await state.status(existing)
                return {"job_id": existing, "status": status.status, "reused": True}
        job_id = await state.submit(payload, owner=owner, background=background)
        if idempotency_key:
            await state.store.put_idempotent(owner, idempotency_key, job_id)
        return {
            "job_id": job_id,
            "status": "queued" if payload.source_url else "running",
            "status_url": f"/v1/jobs/{job_id}",
            "file_url": f"/v1/jobs/{job_id}/file",
        }

    @app.post("/v1/convert/sync", response_model=JobStatus)
    async def convert_sync(
        payload: ConvertRequest,
        owner: Annotated[str, Depends(verify_api_key)],
        wait_seconds: Annotated[int, Query(ge=1, le=3600)] = 3600,
    ) -> JobStatus:
        job_id = await state.submit(payload, owner=owner)
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            status = await state.status(job_id)
            if status.status in {"succeeded", "failed"}:
                return status
            await asyncio.sleep(2.0)
        raise HTTPException(
            status_code=504,
            detail=f"still running; poll /v1/jobs/{job_id}",
            headers={"X-Job-Id": job_id},
        )

    @app.get("/v1/jobs/{job_id}", response_model=JobStatus)
    async def job_status(job_id: str) -> JobStatus:
        return await state.status(validate_job_id(job_id))

    @app.get("/v1/jobs/{job_id}/file")
    async def job_file(job_id: str) -> Response:
        return await state.file_response(validate_job_id(job_id))

    @app.get("/v1/jobs/{job_id}/source", response_model=SourceSummary)
    async def job_source(job_id: str) -> SourceSummary:
        return await state.source_summary(validate_job_id(job_id))

    return app


def create_test_app() -> FastAPI:
    """An app wired to in-memory state (used by tests and ``uv run`` demos)."""
    store = JobStore(MemoryKV())

    class _NoopPool:
        def spawn_convert(self, job_id: str, request: ConvertRequest, owner: str) -> str:
            del request, owner
            return job_id

        def engine_health(self) -> dict[str, Any]:
            return {"nvenc": False, "tiers": {"av1": "software", "h264": "software"}, "gpus": 1}

    return create_app(JobDispatcher(store=store, pool_factory=_NoopPool))


__all__ = [
    "IO_ROOT",
    "JobDispatcher",
    "WorkerPool",
    "create_app",
    "create_test_app",
    "download_to_path",
    "validate_job_id",
    "verify_api_key",
]
