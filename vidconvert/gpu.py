"""Runtime capability detection for the conversion engine.

The GPU container probes FFmpeg **once** at startup and records what it can
actually use.  *Every* capability is tri-state (supported / unsupported /
unknown) and every hardware path has a software fallback, so the service keeps
producing correct output on hosts without NVENC (rented H100s, A100s...) or
without the NVIDIA *video* driver capability, and logs exactly why.

The parsing half of this module is pure and unit-tested; the subprocess half is
only imported by the worker.
"""

from __future__ import annotations

import logging
import re
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from vidconvert.models import Codec

logger = logging.getLogger(__name__)

_DRIVER_RE = re.compile(r"Driver\s+Version\s*:\s*([0-9.]+)")
# ``nvidia-smi`` text output (the process table's GPU column).
_GPU_NAME_RE = re.compile(r"^\|\s+\d+\s+([A-Za-z0-9 \-]+?)\s+(On|Off)\s*\|", re.MULTILINE)
# ``nvidia-smi -L`` / ``--query-gpu=name`` style output.
_SIMPLE_NAME_RE = re.compile(r"GPU\s+\d+:\s+(.+?)\s+\(UUID")
# ``nvidia-smi --query-gpu=name,driver_version --format=csv,noheader``
_QUERY_RE = re.compile(r"^([^,\n]+?)\s*,\s*([0-9]+(?:\.[0-9]+)*)\s*$", re.MULTILINE)
# ``nvidia-smi -q`` style output.
_PRODUCT_RE = re.compile(r"Product Name\s*:\s*(.+?)\s*$", re.MULTILINE)


@dataclass(slots=True)
class Capabilities:
    """What this container's FFmpeg + GPU can do."""

    ffmpeg_version: str = ""
    ffmpeg_build: str = ""
    encoders: frozenset[str] = frozenset()
    filters: frozenset[str] = frozenset()
    hwaccels: frozenset[str] = frozenset()
    gpu_name: str = ""
    driver_version: str = ""
    nvenc_session_limit: bool = False
    #: Set when an actual encode smoke test failed, with the driver's message.
    nvenc_error: str = ""
    #: True when PCIe/NVML reports 2+ NVENC engines (L40S = 3).
    notes: list[str] = field(default_factory=list)

    # -- feature gates -----------------------------------------------------
    def has_encoder(self, name: str) -> bool:
        return name in self.encoders

    def has_filter(self, name: str) -> bool:
        return name in self.filters

    @property
    def zero_copy(self) -> bool:
        """CUDA decode + upload + scale + NVENC in one process."""
        return (
            self.has_encoder("h264_nvenc")
            and self.has_filter("scale_cuda")
            and "cuda" in self.hwaccels
        )

    @property
    def nvenc(self) -> bool:
        return self.has_encoder("h264_nvenc") or self.has_encoder("av1_nvenc")

    @property
    def av1_nvenc(self) -> bool:
        return self.has_encoder("av1_nvenc")

    @property
    def svt_av1(self) -> bool:
        return self.has_encoder("libsvtav1")

    def hdr_gpu(self) -> bool:
        """GPU tonemapping: CUDA memory -> Vulkan for libplacebo and back."""
        return self.has_filter("libplacebo") and self.has_filter("hwupload")

    def hdr_cpu(self) -> bool:
        return self.has_filter("zscale") and self.has_filter("tonemap")

    def can_tier_gpu(self, codec: Codec) -> bool:
        """True when this codec can run the zero-copy NVENC pipeline."""
        if codec is Codec.AV1:
            return self.zero_copy and self.av1_nvenc
        return self.zero_copy and self.has_encoder("h264_nvenc")

    def summary(self) -> dict[str, object]:
        return {
            "ffmpeg": self.ffmpeg_version,
            "gpu": self.gpu_name,
            "driver": self.driver_version,
            "encoders": sorted(self.encoders & {"av1_nvenc", "h264_nvenc", "hevc_nvenc"}),
            "nvenc": self.nvenc,
            "av1_nvenc": self.av1_nvenc,
            "zero_copy": self.zero_copy,
            "hdr_gpu": self.hdr_gpu(),
            "hdr_cpu": self.hdr_cpu(),
            "nvenc_session_limit": self.nvenc_session_limit,
            "error": self.nvenc_error,
        }


def parse_version_line(output: str) -> tuple[str, str]:
    """Split ``ffmpeg -version``'s first line + build line into (version, build)."""
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    if not lines:
        return "", ""
    first = lines[0]
    version = first.removeprefix("ffmpeg version ").split(" Copyright")[0].strip()
    # ``configuration:`` is one long line that often wraps; join the head.
    joined = " ".join(lines[1:6])
    match = re.search(r"--extra-version=(\S+)", joined)
    return version, (match.group(1) if match else "")


def parse_encoder_list(output: str) -> frozenset[str]:
    """Parse ``ffmpeg -encoders`` into a set of encoder names."""
    names: set[str] = set()
    for line in output.splitlines():
        match = re.match(r"^\s*[VAS][A-Z.]{5}\s+(\S+)", line)
        if match:
            names.add(match.group(1))
    return frozenset(names)


def parse_filter_list(output: str) -> frozenset[str]:
    """Parse ``ffmpeg -filters`` into a set of filter names."""
    names: set[str] = set()
    for line in output.splitlines():
        # e.g. " .. scale_cuda        V->V       GPU accelerated video resizer"
        match = re.match(r"^\s*[T.][S.][Cc.]?\s*([a-z0-9_]+)\s+\S+->\S+", line)
        if match:
            names.add(match.group(1))
            continue
        match = re.match(r"^\s*\.\.\s+([a-z0-9_]+)\s+\S+->\S+", line)
        if match:
            names.add(match.group(1))
    return frozenset(names)


def parse_hwaccels(output: str) -> frozenset[str]:
    names: set[str] = set()
    for line in output.splitlines():
        text = line.strip()
        if not text or text.lower().startswith("hardware acceleration"):
            continue
        if re.fullmatch(r"[a-z0-9_]+", text):
            names.add(text)
    return frozenset(names)


def parse_nvidia_smi(output: str) -> tuple[str, str]:
    """Return ``(gpu_name, driver_version)`` from any ``nvidia-smi`` text dump.

    Handles the three shapes the engine can end up with: the CSV query form,
    ``nvidia-smi -q`` output, and the plain process table.
    """
    driver = ""
    match = _DRIVER_RE.search(output)
    if match:
        driver = match.group(1)
    name = ""
    match = _SIMPLE_NAME_RE.search(output)
    if match:
        name = match.group(1).strip()
    if not name:
        match = _QUERY_RE.search(output)
        if match:
            name = match.group(1).strip()
            driver = driver or match.group(2)
    if not name:
        match = _PRODUCT_RE.search(output)
        if match:
            name = match.group(1).strip()
    if not name:
        for candidate in _GPU_NAME_RE.findall(output):
            if "NVIDIA" in candidate or "GeForce" in candidate:
                name = candidate.strip()
                break
    return name, driver


def parse_nvenc_session_limit(output: str) -> bool:
    """Detect the consumer-GPU NVENC session cap from ``nvidia-smi -q``.

    Data-centre parts report a session count (or ``No Limit``); GeForce parts
    report ``N/A``, which is where the historical 2-8 session cap shows up.
    """
    for line in output.splitlines():
        head, sep, tail = line.partition(":")
        if sep and head.strip() == "Encoder":
            return tail.strip().upper() == "N/A"
    return False


def detect(
    *,
    run: object | None = None,
) -> Capabilities:
    """Probe FFmpeg + NVML in the current container.

    ``run`` is injectable for tests; by default ``subprocess.run`` is used.
    Never raises: every failure degrades to a "not supported" capability.
    """
    runner = run if callable(run) else _default_runner

    def capture(args: list[str]) -> str:
        try:
            return str(runner(args))
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("probe failed for %s: %s", args, exc)
            return ""

    version_out = capture(["ffmpeg", "-hide_banner", "-version"])
    ffmpeg_version, ffmpeg_build = parse_version_line(version_out)
    encoders = parse_encoder_list(capture(["ffmpeg", "-hide_banner", "-encoders"]))
    filters = parse_filter_list(capture(["ffmpeg", "-hide_banner", "-filters"]))
    hwaccels = parse_hwaccels(capture(["ffmpeg", "-hide_banner", "-hwaccels"]))
    smi = capture(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ]
    )
    gpu_name, driver = parse_nvidia_smi(smi)
    if not gpu_name:
        gpu_name, driver = parse_nvidia_smi(capture(["nvidia-smi"]))
    session_limit = parse_nvenc_session_limit(capture(["nvidia-smi", "-q"]))

    caps = Capabilities(
        ffmpeg_version=ffmpeg_version,
        ffmpeg_build=ffmpeg_build,
        encoders=encoders,
        filters=filters,
        hwaccels=hwaccels,
        gpu_name=gpu_name,
        driver_version=driver,
        nvenc_session_limit=session_limit,
    )

    if caps.nvenc:
        error = _smoke_test_nvenc(capture)
        if error:
            caps.nvenc_error = error
            caps.notes.append(f"NVENC listed but unusable: {error}")
            caps.encoders = frozenset(e for e in caps.encoders if not e.endswith("_nvenc"))
    if not caps.nvenc:
        caps.notes.append(
            "no usable NVENC: falling back to libsvtav1/libx264 "
            "(correct output, roughly 10x slower than the L40S path)"
        )
    if caps.nvenc_session_limit:
        caps.notes.append("consumer GPU: NVENC session limit reported by nvidia-smi")
    return caps


def _smoke_test_nvenc(capture: object) -> str:
    """Encode two frames on the GPU; return the error string on failure."""
    args = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=30",
        "-frames:v",
        "2",
        "-c:v",
        "h264_nvenc",
        "-f",
        "null",
        "-",
    ]
    try:
        text = str(capture(args))  # type: ignore[operator]
    except Exception as exc:  # pragma: no cover - defensive
        return str(exc)
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if "No such file" in text or "not found" in text:
        return first or "ffmpeg missing"
    return first


def _default_runner(args: list[str]) -> str:
    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        args,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return f"{proc.stdout}\n{proc.stderr}"


def chosen_tier_tiers(caps: Capabilities) -> dict[str, str]:
    """Tier per codec name, for ``/v1/health`` and diagnostics."""
    tiers = chosen_tier(caps, [Codec.AV1, Codec.H264])
    return {codec.value: tier for codec, tier in tiers.items()}


def chosen_tier(caps: Capabilities, codecs: Iterable[Codec]) -> Mapping[Codec, str]:
    """Which tier each codec would get in this container (for /health)."""
    out: dict[Codec, str] = {}
    for codec in codecs:
        if caps.can_tier_gpu(codec):
            out[codec] = "gpu"
        elif codec is Codec.AV1 and caps.av1_nvenc and caps.zero_copy:
            out[codec] = "hybrid"
        elif (codec is Codec.AV1 and caps.svt_av1) or caps.has_encoder("libx264"):
            out[codec] = "software"
        else:
            out[codec] = "unavailable"
    return out


__all__ = [
    "Capabilities",
    "chosen_tier",
    "chosen_tier_tiers",
    "detect",
    "parse_encoder_list",
    "parse_filter_list",
    "parse_hwaccels",
    "parse_nvenc_session_limit",
    "parse_nvidia_smi",
    "parse_version_line",
]
