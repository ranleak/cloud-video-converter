"""Job storage: results/probe data in a ``modal.Dict``, files on a Volume.

The web tier and GPU workers need a small, strongly consistent shared store;
``modal.Dict`` provides that without a database. Key layout::

    job:<id>          result (or queued/running/failed record)
    job:<id>:source   probed SourceInfo (served by GET /v1/jobs/{id}/source)
    job:<id>:owner    client identity, for retention accounting
    idem:<owner>:<k>  idempotency key -> job id
    engine:health     capabilities published by the last GPU container

The store talks to an :class:`AsyncKeyValue` protocol instead of ``modal.Dict``
directly, so the whole thing is unit testable with an in-memory fake.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from vidconvert.models import JobResult, SourceInfo

logger = logging.getLogger(__name__)

DICT_NAME = "vidconv-jobs"
OUTPUT_PREFIX = "out"
INPUT_PREFIX = "in"
HEALTH_KEY = "engine:health"


@runtime_checkable
class AsyncKeyValue(Protocol):
    """The tiny slice of ``modal.Dict`` this package uses, made async."""

    async def put(self, key: str, value: Any, *, skip_if_exists: bool = False) -> Any: ...

    async def get(self, key: str, default: Any = None) -> Any: ...

    async def pop(self, key: str, default: Any = None) -> Any: ...


class ModalDictKV:
    """Adapt ``modal.Dict`` (sync API with ``.aio`` twins) to :class:`AsyncKeyValue`."""

    def __init__(self, dictionary: Any) -> None:
        self._dict = dictionary

    async def put(self, key: str, value: Any, *, skip_if_exists: bool = False) -> Any:
        return await self._dict.put.aio(key, value, skip_if_exists=skip_if_exists)

    async def get(self, key: str, default: Any = None) -> Any:
        return await self._dict.get.aio(key, default)

    async def pop(self, key: str, default: Any = None) -> Any:
        return await self._dict.pop.aio(key, default)


class MemoryKV:
    """In-memory :class:`AsyncKeyValue` for tests and local runs."""

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self.data: dict[str, Any] = dict(initial or {})

    async def put(self, key: str, value: Any, *, skip_if_exists: bool = False) -> bool:
        if skip_if_exists and key in self.data:
            return False
        self.data[key] = value
        return True

    async def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    async def pop(self, key: str, default: Any = None) -> Any:
        return self.data.pop(key, default)

    async def __len__(self) -> int:
        return len(self.data)


@dataclass(slots=True)
class JobStore:
    """Typed domain operations over an :class:`AsyncKeyValue`."""

    kv: AsyncKeyValue

    @classmethod
    def from_modal(cls, dictionary: Any) -> JobStore:
        return cls(ModalDictKV(dictionary))

    # -- raw --------------------------------------------------------------
    async def _put(self, key: str, value: Any, *, skip_if_exists: bool = False) -> Any:
        return await self.kv.put(key, value, skip_if_exists=skip_if_exists)

    async def _get(self, key: str, default: Any = None) -> Any:
        return await self.kv.get(key, default)

    # -- job records ------------------------------------------------------
    async def mark_queued(self, job_id: str, *, owner: str, started: float) -> None:
        await self._put(f"job:{job_id}", {"job_id": job_id, "status": "queued", "started": started})
        if owner:
            await self._put(f"job:{job_id}:owner", owner)

    async def mark_running(self, job_id: str, *, started: float) -> None:
        await self._put(
            f"job:{job_id}", {"job_id": job_id, "status": "running", "started": started}
        )

    async def put_result(self, result: JobResult) -> None:
        await self._put(f"job:{result.job_id}", result.model_dump(mode="json"))

    async def get_record(self, job_id: str) -> dict[str, Any] | None:
        value = await self._get(f"job:{job_id}")
        return value if isinstance(value, dict) else None

    async def put_failure(self, job_id: str, *, error: str, owner: str = "") -> None:
        await self._put(
            f"job:{job_id}",
            {"job_id": job_id, "status": "failed", "error": error, "owner": owner},
        )

    async def forget(self, job_id: str) -> None:
        for key in (f"job:{job_id}", f"job:{job_id}:source", f"job:{job_id}:owner"):
            try:
                await self.kv.pop(key)
            except Exception:
                logger.debug("cleanup miss for %s", key)

    # -- probe data -------------------------------------------------------
    async def put_source(self, job_id: str, source: SourceInfo) -> None:
        await self._put(f"job:{job_id}:source", source.model_dump(mode="json"))

    async def get_source(self, job_id: str) -> SourceInfo | None:
        value = await self._get(f"job:{job_id}:source")
        if not isinstance(value, dict):
            return None
        try:
            return SourceInfo.model_validate(value)
        except ValueError:
            return None

    # -- idempotency ------------------------------------------------------
    async def get_idempotent(self, owner: str, key: str) -> str | None:
        value = await self._get(f"idem:{owner}:{key}")
        return value if isinstance(value, str) else None

    async def put_idempotent(self, owner: str, key: str, job_id: str) -> None:
        await self._put(f"idem:{owner}:{key}", job_id)

    # -- engine health ----------------------------------------------------
    async def put_health(self, health: dict[str, Any]) -> None:
        await self._put(HEALTH_KEY, health)

    async def get_health(self) -> dict[str, Any] | None:
        value = await self._get(HEALTH_KEY)
        return value if isinstance(value, dict) else None


__all__ = [
    "DICT_NAME",
    "HEALTH_KEY",
    "INPUT_PREFIX",
    "OUTPUT_PREFIX",
    "AsyncKeyValue",
    "JobStore",
    "MemoryKV",
    "ModalDictKV",
]
