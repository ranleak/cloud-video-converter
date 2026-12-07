"""Job store semantics over the async key/value abstraction."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

from vidconvert.models import JobResult, SourceInfo
from vidconvert.storage import JobStore, MemoryKV

T = TypeVar("T")


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def test_queued_then_running_records() -> None:
    store = JobStore(MemoryKV())
    run(store.mark_queued("job1", owner="anon", started=100.0))
    record = run(store.get_record("job1"))
    assert record == {"job_id": "job1", "status": "queued", "started": 100.0}
    run(store.mark_running("job1", started=101.0))
    running = run(store.get_record("job1"))
    assert running is not None
    assert running["status"] == "running"


def test_result_round_trip() -> None:
    store = JobStore(MemoryKV())
    result = JobResult(
        job_id="job2",
        status="succeeded",
        encoder="av1_nvenc",
        codec="av1",
        output_bytes=42,
        speedup=9.9,
        warnings=["cpu decode"],
    )
    run(store.put_result(result))
    record = run(store.get_record("job2"))
    assert record is not None
    assert JobResult.model_validate(record) == result


def test_failure_record() -> None:
    store = JobStore(MemoryKV())
    run(store.put_failure("job3", error="nope", owner="anon"))
    record = run(store.get_record("job3"))
    assert record is not None
    assert record["status"] == "failed"
    assert record["error"] == "nope"


def test_source_round_trip_and_bad_data() -> None:
    store = JobStore(MemoryKV())
    source = SourceInfo(video_codec="hevc", width=1920, height=1080, fps=24)
    run(store.put_source("job4", source))
    assert run(store.get_source("job4")) == source
    # Corrupt payloads degrade to None rather than raising inside a request.
    asyncio.run(store.kv.put("job:job4:source", {"width": "not-a-number"}))
    assert run(store.get_source("job4")) is None


def test_forget_removes_everything() -> None:
    store = JobStore(MemoryKV())
    run(store.mark_queued("job5", owner="anon", started=0))
    run(store.put_source("job5", SourceInfo(video_codec="h264")))
    run(store.forget("job5"))
    assert run(store.get_record("job5")) is None
    assert run(store.get_source("job5")) is None


def test_idempotency_keys_are_scoped_to_the_owner() -> None:
    store = JobStore(MemoryKV())
    run(store.put_idempotent("alice", "k1", "job6"))
    assert run(store.get_idempotent("alice", "k1")) == "job6"
    assert run(store.get_idempotent("bob", "k1")) is None


def test_health_snapshot() -> None:
    store = JobStore(MemoryKV())
    run(store.put_health({"nvenc": True, "gpu": "L40S"}))
    health = run(store.get_health())
    assert health is not None and health["nvenc"] is True


def test_memory_kv_skip_if_exists() -> None:
    kv = MemoryKV()
    assert run(kv.put("a", 1)) is True
    assert run(kv.put("a", 2, skip_if_exists=True)) is False
    assert run(kv.get("a")) == 1
    assert run(kv.pop("a")) == 1
    assert run(kv.pop("a", "gone")) == "gone"
