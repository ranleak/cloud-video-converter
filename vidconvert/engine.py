"""The conversion engine: everything that runs inside a GPU container.

One :class:`JobEngine` is created per container (by ``modal.enter``) and reused
for every job scheduled onto that container.  A job runs as:

``fetch -> probe -> plan -> encode segments in parallel -> join -> publish``

Processes are spawned with ``asyncio.create_subprocess_exec`` (never a shell),
their stderr is tee'd to per-stage log files, and every failure carries the log
tail back to the API so clients see *why* ffmpeg refused a file.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from vidconvert.ffmpeg_cmd import (
    SegmentSpec,
    concat_command,
    concat_list_file,
    download_args,
    probe_args,
    segment_command,
)
from vidconvert.gpu import Capabilities
from vidconvert.models import ConvertRequest, JobResult, SourceInfo, StageRecord
from vidconvert.plan import ConversionPlan, build_plan, describe, segment_specs
from vidconvert.probe import pick_source_info
from vidconvert.storage import INPUT_PREFIX, OUTPUT_PREFIX, JobStore

logger = logging.getLogger(__name__)

#: Mount point of the shared ``vidconv-io`` volume in every container.
IO_ROOT = Path("/io")
#: Per-job scratch space. Container-local, so jobs never see each other's files.
WORK_ROOT = Path("/tmp/vidconv")  # noqa: S108 - container-local scratch
#: Hard cap on a single output (MP4 sample tables and client sanity).
MAX_OUTPUT_BYTES = 8 * 1024**3
#: Refuse inputs we would spend more time streaming than encoding.
MAX_INPUT_SECONDS = 6 * 3600


#: Webhook delivery: short timeouts and no redirects, so a slow or hostile
#: endpoint can never hold a GPU container (or be used as an SSRF pivot).
WEBHOOK_TIMEOUT_S = 10.0
WEBHOOK_ATTEMPTS = 2


async def deliver_webhook(url: str, payload: dict[str, object]) -> bool:
    """POST the job outcome to ``url``. Best effort: never raises.

    Redirects are refused and the body is a plain JSON document, so a
    mismatched endpoint sees a clear 4xx instead of a silent redirect loop.
    """
    import httpx

    headers = {"content-type": "application/json", "user-agent": "cloud-video-converter"}
    timeout = httpx.Timeout(connect=5.0, read=WEBHOOK_TIMEOUT_S, write=5.0, pool=5.0)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        for attempt in range(1, WEBHOOK_ATTEMPTS + 1):
            try:
                response = await client.post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                logger.warning("webhook %s attempt %d failed: %s", url, attempt, exc)
                continue
            # 2xx means delivered. A 3xx is *not* success: with redirects
            # refused it means the URL moved, and silently following it would
            # let a caller pivot the POST at another host (SSRF).
            if 200 <= response.status_code < 300:
                logger.warning("webhook %s delivered (%d)", url, response.status_code)
                return True
            logger.warning("webhook %s rejected: HTTP %d", url, response.status_code)
            return False
    return False


class ConversionError(RuntimeError):
    """A user-visible conversion failure with an ffmpeg log excerpt attached."""

    def __init__(self, message: str, *, log_tail: str = "") -> None:
        super().__init__(message)
        self.log_tail = log_tail


@dataclass(slots=True)
class JobPaths:
    """All filesystem locations for one job."""

    job_id: str
    root: Path
    input: Path
    output: Path

    @classmethod
    def create(cls, job_id: str, *, work_root: Path = WORK_ROOT) -> JobPaths:
        safe = validate_job_id(job_id)
        root = work_root / safe
        for sub in ("segments", "logs"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        return cls(job_id=safe, root=root, input=root / "input", output=root / "output.mp4")

    def segment_dir(self) -> Path:
        return self.root / "segments"

    def log(self, name: str) -> Path:
        return self.root / "logs" / f"{name}.log"


def validate_job_id(job_id: str) -> str:
    """Reject anything that is not a plain token (path traversal defence)."""
    cleaned = job_id.strip()
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
    if not cleaned or not set(cleaned) <= allowed:
        raise ConversionError(f"invalid job id {job_id!r}")
    return cleaned


async def run_process(
    args: Sequence[str],
    *,
    name: str,
    log_path: Path,
    deadline_seconds: float,
    capture_stdout: bool = False,
) -> tuple[int, str, bytes]:
    """Run a command and return ``(returncode, stderr_tail, stdout_bytes)``.

    stderr is tee'd to ``log_path`` (kept for support and debugging); stdout is
    only captured when the caller needs it (ffprobe's JSON document).
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE if capture_stdout else asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    tail: list[str] = []
    assert proc.stderr is not None

    async def _pump_stderr() -> None:
        with log_path.open("wb") as handle:
            while True:
                line = await proc.stderr.readline()  # type: ignore[union-attr]
                if not line:
                    return
                handle.write(line)
                tail.append(line.decode("utf-8", "replace").rstrip())
                if len(tail) > 200:
                    del tail[:100]

    async def _pump_stdout() -> bytes:
        if proc.stdout is None:
            return b""
        return await proc.stdout.read()

    try:
        _, stdout = await asyncio.wait_for(
            asyncio.gather(_pump_stderr(), _pump_stdout()), timeout=deadline_seconds
        )
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise ConversionError(f"{name} timed out after {deadline_seconds:.0f}s") from None
    rc = await proc.wait()
    return rc, "\n".join(tail[-40:]), stdout


@dataclass(slots=True)
class JobEngine:
    """Reusable engine bound to one GPU container."""

    caps: Capabilities
    store: JobStore
    gpu_count: int = 1
    io_root: Path = IO_ROOT
    work_root: Path = WORK_ROOT
    stages: list[StageRecord] = field(default_factory=list)

    # -- public API -------------------------------------------------------
    async def run(
        self,
        request: ConvertRequest,
        *,
        job_id: str,
        output_path: Path | None = None,
    ) -> JobResult:
        """Execute one job end to end and publish the MP4 to the volume.

        ``callback_url`` (when set) receives exactly one POST with the outcome,
        success or failure, before this coroutine returns or raises.
        """
        try:
            result = await self._run_inner(request, job_id=job_id, output_path=output_path)
        except ConversionError as exc:
            if request.callback_url:
                await deliver_webhook(
                    request.callback_url,
                    {"status": "failed", "job_id": job_id, "error": str(exc)},
                )
            raise
        if request.callback_url:
            await deliver_webhook(
                request.callback_url,
                {
                    "status": result.status,
                    "job_id": job_id,
                    "result": result.model_dump(mode="json"),
                    "file_url": f"/v1/jobs/{job_id}/file",
                },
            )
        return result

    async def _run_inner(
        self,
        request: ConvertRequest,
        *,
        job_id: str,
        output_path: Path | None = None,
    ) -> JobResult:
        started = time.monotonic()
        paths = JobPaths.create(job_id, work_root=self.work_root)
        stages: list[StageRecord] = []
        warnings: list[str] = []

        mark = time.monotonic()
        await self._stage_input(request, paths, warnings)
        stages.append(StageRecord(name="input", seconds=round(time.monotonic() - mark, 3)))

        mark = time.monotonic()
        source = await self.probe(str(paths.input), log_dir=paths.root / "logs")
        await self.store.put_source(job_id, source)
        stages.append(StageRecord(name="probe", seconds=round(time.monotonic() - mark, 3)))
        self._guard_source(source)

        mark = time.monotonic()
        plan = build_plan(source, request, self.caps, gpu_count=self.gpu_count)
        stages.append(
            StageRecord(
                name="plan",
                seconds=round(time.monotonic() - mark, 3),
                detail=json.dumps(describe(plan)),
            )
        )
        warnings.extend(plan.warnings)
        if not self.caps.nvenc:
            warnings.append(
                f"NVENC unavailable on this host ({self.caps.gpu_name or 'no NVIDIA GPU'}); "
                f"encoded with {plan.encoder.name} on CPU"
            )

        mark = time.monotonic()
        segments = await self._encode(plan, source, paths)
        stages.append(StageRecord(name="encode", seconds=round(time.monotonic() - mark, 3)))

        mark = time.monotonic()
        await self._join(plan, source, segments, paths, faststart=request.faststart)
        stages.append(StageRecord(name="join", seconds=round(time.monotonic() - mark, 3)))

        output = output_path or (self.io_root / OUTPUT_PREFIX / f"{paths.job_id}.mp4")
        size = await asyncio.to_thread(self._publish, paths.output, output)

        wall = time.monotonic() - started
        result = JobResult(
            job_id=paths.job_id,
            status="succeeded",
            output_key=f"{OUTPUT_PREFIX}/{paths.job_id}.mp4",
            output_bytes=size,
            duration_seconds=round(source.duration, 3),
            codec=plan.profile.codec.value,
            encoder=plan.encoder.name,
            scaled=not plan.scale.is_identity,
            speedup=round((source.duration or 0) / wall, 2) if wall > 0 else 0.0,
            wall_seconds=round(wall, 2),
            engine=f"{plan.tier.value}/{plan.decode.value}",
            stages=stages,
            warnings=warnings,
        )
        await self.store.put_result(result)
        await asyncio.to_thread(shutil.rmtree, paths.root, True)
        logger.warning(
            "job %s published: %s %s, %.1f MB, %.1fx realtime",
            job_id,
            plan.encoder.name,
            plan.profile.codec.value,
            size / 1e6,
            result.speedup,
        )
        return result

    async def probe(self, path_or_url: str, *, log_dir: Path) -> SourceInfo:
        """Run ffprobe and parse the JSON document it prints on stdout."""
        rc, tail, stdout = await run_process(
            probe_args(path_or_url),
            name="ffprobe",
            log_path=log_dir / "ffprobe.json",
            deadline_seconds=180,
            capture_stdout=True,
        )
        if rc != 0:
            raise ConversionError(
                "could not read the input: ffprobe failed (corrupt, encrypted or "
                "an unsupported container)",
                log_tail=tail,
            )
        try:
            document = json.loads(stdout or b"{}")
        except json.JSONDecodeError as exc:
            raise ConversionError(f"ffprobe returned invalid JSON: {exc}") from exc
        try:
            return pick_source_info(document)
        except ValueError as exc:
            raise ConversionError(str(exc), log_tail=tail) from exc

    # -- stages -----------------------------------------------------------
    async def _stage_input(
        self, request: ConvertRequest, paths: JobPaths, warnings: list[str]
    ) -> None:
        if request.source_key:
            source = self.io_root / request.source_key
            if not source.exists():
                raise ConversionError(
                    f"source_key {request.source_key!r} was not found on the volume"
                )
            paths.input = source
            return
        assert request.source_url is not None
        rc, tail, _ = await run_process(
            download_args(request.source_url, str(paths.input)),
            name="download",
            log_path=paths.log("download"),
            deadline_seconds=2 * 3600,
        )
        if rc != 0 or not paths.input.exists():
            raise ConversionError(
                "failed to download the source (the URL must be publicly reachable "
                "and serve a video file)",
                log_tail=tail,
            )
        warnings.append("remote input downloaded; pass source_key to skip this step")

    def _guard_source(self, source: SourceInfo) -> None:
        if source.duration > MAX_INPUT_SECONDS:
            raise ConversionError(
                f"input is {source.duration / 3600:.1f} h; the per-job limit is "
                f"{MAX_INPUT_SECONDS / 3600:.0f} h"
            )
        if source.width_after_rotation <= 0 or source.height_after_rotation <= 0:
            raise ConversionError("input video has no usable resolution metadata")

    async def _encode(
        self, plan: ConversionPlan, source: SourceInfo, paths: JobPaths
    ) -> list[SegmentSpec]:
        # The planner already decided how many segments this job earns (it
        # knows the duration, tier and GPU count); the engine just lays them
        # out. GPU-tier jobs are pinned one segment per GPU so each encoder
        # owns a device; HYBRID jobs stripe a single session across all NVENC
        # engines and therefore run one segment.
        strategy = "segments" if plan.segment_count > 1 else "stripes"
        bounds = segment_specs(plan, source)
        segments = [
            SegmentSpec(
                index=index,
                start=start,
                end=end,
                output=str(paths.segment_dir() / f"seg_{index:03d}.mp4"),
                gpu_index=(index % max(1, self.gpu_count)) if strategy == "segments" else 0,
            )
            for index, (start, end) in enumerate(bounds)
        ]
        logger.warning(
            "encoding %d segment(s) on %d GPU(s) [%s]", len(segments), self.gpu_count, strategy
        )

        async def one(segment: SegmentSpec) -> None:
            args = segment_command(
                plan,
                source,
                segment,
                input_url=str(paths.input),
                gpu_index=segment.gpu_index,
            )
            started = time.monotonic()
            rc, tail, _ = await run_process(
                args,
                name=f"segment {segment.index}",
                log_path=paths.log(f"segment_{segment.index:03d}"),
                deadline_seconds=6 * 3600,
            )
            logger.warning(
                "segment %d [%.1f-%.1fs] gpu=%d in %.1fs rc=%d",
                segment.index,
                segment.start,
                segment.end,
                segment.gpu_index,
                time.monotonic() - started,
                rc,
            )
            if rc != 0:
                raise ConversionError(
                    f"segment {segment.index} failed (ffmpeg exit {rc})", log_tail=tail
                )

        await asyncio.gather(*(one(segment) for segment in segments))
        return segments

    async def _join(
        self,
        plan: ConversionPlan,
        source: SourceInfo,
        segments: list[SegmentSpec],
        paths: JobPaths,
        *,
        faststart: bool,
    ) -> None:
        if len(segments) == 1 and Path(segments[0].output) != paths.output:
            shutil.move(segments[0].output, paths.output)
            return
        if len(segments) == 1:
            return
        manifest = concat_list_file(segments, str(paths.root / "concat.txt"))
        rc, tail, _ = await run_process(
            concat_command(
                manifest,
                output=str(paths.output),
                faststart=faststart,
                plan=plan,
                source=source,
            ),
            name="concat",
            log_path=paths.log("concat"),
            deadline_seconds=1800,
        )
        if rc != 0 or not paths.output.exists():
            raise ConversionError("failed to join encoded segments", log_tail=tail)

    def _publish(self, produced: Path, destination: Path) -> int:
        """Move the finished MP4 onto the volume and make it visible."""
        if not produced.exists():
            raise ConversionError("the encoder produced no output file")
        size = produced.stat().st_size
        if size > MAX_OUTPUT_BYTES:
            raise ConversionError(
                f"output is {size / 1e9:.1f} GB; the limit is {MAX_OUTPUT_BYTES / 1e9:.0f} GB"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(produced), destination)
        return size


__all__ = [
    "INPUT_PREFIX",
    "IO_ROOT",
    "MAX_INPUT_SECONDS",
    "MAX_OUTPUT_BYTES",
    "WORK_ROOT",
    "ConversionError",
    "JobEngine",
    "JobPaths",
    "run_process",
    "validate_job_id",
]
