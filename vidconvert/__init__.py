"""cloud-video-converter: GPU-accelerated video conversion on Modal.com.

The package is split into small, dependency-light modules so that most of the
transcoding logic can be unit tested on a laptop without a GPU or Modal account:

``models``
    Pydantic request/response models shared by the web tier and the workers.
``probe``
    Parsing of ``ffprobe`` JSON into a typed :class:`~vidconvert.models.SourceInfo`.
``catalog``
    Encoder definitions and quality ladders (NVENC, SVT-AV1, x264).
``plan``
    Pure functions that turn *(source, request, capabilities)* into an ffmpeg
    pipeline plan: decode path, filters, encoder, audio handling, segmentation.
``ffmpeg_cmd``
    Builds argument vectors for the segments, the concat step and the final mux.
``gpu``
    Runtime capability detection (NVENC/NVDEC/filters) with graceful fallback.
``convert``
    The orchestrator that actually runs a job inside a GPU container.
``api``
    The FastAPI application served by ``@modal.asgi_app``.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
