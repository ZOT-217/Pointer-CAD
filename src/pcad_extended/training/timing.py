"""Opt-in continuous host/GC diagnostics. No CUDA synchronization or GC policy changes."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import atexit
import collections
import faulthandler
import gc
import json
import os
import signal
import tempfile
import threading
import time

_active_forward = ContextVar("b4_forward_timing", default=None)
_session = None


def clock():
    return (time.monotonic_ns(), time.process_time_ns(), time.thread_time_ns())


class Session:
    def __init__(self, rank):
        self.rank, self.pid = rank, os.getpid()
        self.step, self.phases = None, []
        self.gc_start, self.recent_gc = {}, collections.deque(maxlen=128)
        self.gc_totals = {
            g: dict(
                starts=0,
                stops=0,
                duration_seconds=0.0,
                process_cpu_seconds=0.0,
                thread_cpu_seconds=0.0,
                collected=0,
                uncollectable=0,
            )
            for g in range(3)
        }
        self.publish_requested = threading.Event()
        self.last_error = None
        self.stop = threading.Event()
        run = os.environ["B4_DIAG_RUN_ID"]
        if not run or Path(run).name != run or run in {".", ".."}:
            raise ValueError("B4_DIAG_RUN_ID must be a single directory name")
        self.local = Path(
            tempfile.mkdtemp(
                prefix=f"b4-diag-{run}-rank{rank}-",
                dir=os.environ.get("B4_DIAG_SCRATCH", "/tmp"),
            )
        )
        self.remote = (
            Path(os.environ["B4_DIAG_DIR"]) / run / f"rank-{rank}-pid-{self.pid}"
        )
        self.offsets = {}
        self.handles = {
            name: (self.local / name).open("a", buffering=1)
            for name in (
                "gc.jsonl",
                "slow-steps.jsonl",
                "summaries.jsonl",
                "events.jsonl",
            )
        }
        self.gc_fd = os.open(str(self.local / "gc.jsonl"), os.O_WRONLY | os.O_APPEND)
        self.previous_callback = self.gc_event
        gc.callbacks.append(self.previous_callback)
        self.stack_handle = None
        self.stack_signal = None
        # SIGUSR2 is unused in inspected trainer (only SIGINT/SIGTERM). Verify
        # the ACTUAL handler at startup as well; never replace a custom handler.
        if os.environ.get("B4_DIAG_STACK_SIGNAL", "0") == "1":
            candidate = signal.SIGUSR2
            if signal.getsignal(candidate) == signal.SIG_DFL:
                self.stack_handle = (self.local / "python-stacks.log").open(
                    "a", buffering=1
                )
                faulthandler.register(
                    candidate, file=self.stack_handle, all_threads=True, chain=False
                )
                self.stack_signal = int(candidate)
        self.write(
            "events.jsonl",
            dict(
                event="startup",
                local_dir=str(self.local),
                gc_enabled=gc.isenabled(),
                gc_threshold=gc.get_threshold(),
                stack_signal=self.stack_signal,
                note="No forced CUDA sync; phase times are host wall/CPU.",
            ),
        )
        self.worker = threading.Thread(
            target=self.loop, name="b4-diag-publisher", daemon=True
        )
        self.worker.start()
        atexit.register(self.close)

    def common(self):
        return dict(
            rank=self.rank,
            pid=self.pid,
            utc_ns=time.time_ns(),
            monotonic_ns=time.monotonic_ns(),
            step=self.step,
        )

    def write(self, name, value):
        try:
            self.handles[name].write(
                json.dumps(dict(self.common(), **value), default=str) + "\n"
            )
        except Exception as exc:
            self.last_error = repr(exc)

    def gc_event(self, phase, info):
        # No heap scans, explicit collection, threshold changes, AFS I/O or
        # low-generation per-event JSON. Detailed writes are local only.
        try:
            generation = info["generation"]
            now = clock()
            totals = self.gc_totals[generation]
            if phase == "start":
                totals["starts"] += 1
                context = (self.step, self.phases[-1] if self.phases else None)
                begun = (now, time.time_ns(), threading.get_ident(), context)
                self.gc_start[generation] = begun
                if generation == 2:
                    self.record_gc_boundary("start", generation, begun, now, info)
            elif phase == "stop":
                begun = self.gc_start.pop(generation, None)
                if begun is None:
                    return
                duration = (now[0] - begun[0][0]) / 1e9
                totals["stops"] += 1
                totals["duration_seconds"] += duration
                totals["process_cpu_seconds"] += (now[1] - begun[0][1]) / 1e9
                totals["thread_cpu_seconds"] += (now[2] - begun[0][2]) / 1e9
                totals["collected"] += info.get("collected", 0)
                totals["uncollectable"] += info.get("uncollectable", 0)
                if generation == 2 or duration > 1:
                    if generation != 2:
                        # Start was kept in memory. Emit its original timestamp,
                        # marked retrospective, when the long duration is known.
                        self.record_gc_boundary(
                            "start",
                            generation,
                            begun,
                            begun[0],
                            info,
                            retrospective=True,
                        )
                    self.record_gc_boundary("stop", generation, begun, now, info)
        except Exception as exc:
            self.last_error = repr(exc)

    def record_gc_boundary(
        self, phase, generation, begun, now, info, retrospective=False
    ):
        start_clock, start_utc, thread_id, context = begun
        row = dict(
            rank=self.rank,
            pid=self.pid,
            event="gc_" + phase,
            utc_ns=start_utc if phase == "start" else time.time_ns(),
            monotonic_ns=now[0],
            process_cpu_ns=now[1],
            thread_cpu_ns=now[2],
            generation=generation,
            thread_id=thread_id,
            step=context[0],
            phase=context[1],
            retrospective=retrospective,
        )
        if phase == "stop":
            row.update(
                duration_seconds=(now[0] - start_clock[0]) / 1e9,
                process_cpu_seconds=(now[1] - start_clock[1]) / 1e9,
                thread_cpu_seconds=(now[2] - start_clock[2]) / 1e9,
                collected=info.get("collected"),
                uncollectable=info.get("uncollectable"),
            )
        self.recent_gc.append(row)  # Important events only, no Gen0/1 flooding.
        os.write(self.gc_fd, (json.dumps(row, default=str) + "\n").encode())
        self.publish_requested.set()

    def gc_summary(self, final=False):
        # The GIL serializes Python updates; copy only three small counters.
        return dict(
            self.common(),
            event="gc_summary",
            final=final,
            generations={g: dict(v) for g, v in self.gc_totals.items()},
            active_generations=list(self.gc_start),
            gc_enabled=gc.isenabled(),
            gc_threshold=gc.get_threshold(),
        )

    def entry(self, stage, metadata):
        row = dict(self.common(), phase=stage, metadata=metadata)
        self.phases.append(row)
        # In-progress breadcrumb survives a forward which never returns. Atomic
        # overwrite on local scratch, not a per-stage AFS write or growing trace.
        self.breadcrumb()

    def breadcrumb(self):
        try:
            path = self.local / "current-phase.json"
            tmp = self.local / "current-phase.tmp"
            tmp.write_text(
                json.dumps(
                    dict(
                        self.common(),
                        phase_stack=self.phases,
                        publisher_error=self.last_error,
                    ),
                    default=str,
                )
                + "\n"
            )
            os.replace(tmp, path)
        except Exception as exc:
            self.last_error = repr(exc)

    def leave(self):
        self.phases.pop()
        self.breadcrumb()

    def loop(self):
        period = max(10.0, float(os.environ.get("B4_DIAG_PUBLISH_SECONDS", "60")))
        while not self.stop.is_set():
            self.publish_requested.wait(period)
            self.publish_requested.clear()
            if not self.stop.is_set():
                self.publish()

    def publish(self, final=False):
        # Only the publisher thread (or close after join) touches remote files.
        # Each process/run has unique paths; append incremental completed lines.
        try:
            self.remote.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(self.gc_summary(final=final)) + "\n"
            (self.local / "gc-summary.json").write_text(payload)
            summary_tmp = self.remote / "gc-summary.tmp"
            summary_tmp.write_text(payload)
            os.replace(summary_tmp, self.remote / "gc-summary.json")
            for name in (
                "gc.jsonl",
                "slow-steps.jsonl",
                "summaries.jsonl",
                "events.jsonl",
                "python-stacks.log",
            ):
                src = self.local / name
                if not src.exists():
                    continue
                offset = self.offsets.get(name, 0)
                with src.open("rb") as stream:
                    stream.seek(offset)
                    chunk = stream.read(4 * 1024 * 1024)
                end = chunk.rfind(b"\n") + 1
                if end:
                    with (self.remote / name).open("ab") as stream:
                        stream.write(chunk[:end])
                    self.offsets[name] = offset + end
            current = self.local / "current-phase.json"
            if current.exists():
                payload = current.read_bytes()
                tmp = self.remote / "current-phase.tmp"
                tmp.write_bytes(payload)
                os.replace(tmp, self.remote / "current-phase.json")
        except Exception as exc:
            self.last_error = repr(exc)

    def close(self):
        if self.stop.is_set():
            return
        if self.previous_callback in gc.callbacks:
            gc.callbacks.remove(self.previous_callback)
        self.stop.set()
        self.publish_requested.set()
        # Normal shutdown explicitly flushes the compact final summary and
        # remaining important events. No daemon-only final write that can vanish.
        self.worker.join()
        self.publish(final=True)


def start_diagnostics(rank):
    global _session
    if os.environ.get("B4_DIAG_DIR") and _session is None:
        _session = Session(rank)
    return _session


class UpdateTiming:
    def __init__(self, step, rank, device):
        self.step, self.rank, self.device = step, rank, device
        self.rows = []
        self.started = clock()
        self.session = _session
        self.session.step = step
        self.session.entry("optimizer_step", {})
        self.cuda_enabled = (
            int(os.environ.get("B4_DIAG_CUDA_START_STEP", "0"))
            <= step
            < int(os.environ.get("B4_DIAG_CUDA_START_STEP", "0"))
            + int(os.environ.get("B4_DIAG_CUDA_STEPS", "0"))
        )

    @contextmanager
    def span(self, stage, **metadata):
        session = self.session
        started, utc_ns = clock(), time.time_ns()
        session.entry(stage, metadata)
        events = None
        if self.cuda_enabled:
            import torch

            events = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            events[0].record()
        try:
            yield
        finally:
            if events:
                events[1].record()
            ended = clock()
            self.rows.append(
                dict(
                    stage=stage,
                    utc_ns=utc_ns,
                    monotonic_ns=started[0],
                    host_wall_seconds=(ended[0] - started[0]) / 1e9,
                    process_cpu_seconds=(ended[1] - started[1]) / 1e9,
                    thread_cpu_seconds=(ended[2] - started[2]) / 1e9,
                    cuda_events=events,
                    **metadata,
                )
            )
            session.leave()

    def publish(self, **metadata):
        seconds = (time.monotonic_ns() - self.started[0]) / 1e9
        for row in self.rows:
            events = row.pop("cuda_events", None)
            if events:
                # Query only, never synchronize. Stream elapsed can include idle
                # host gaps and collective waits: NOT pure GPU compute time.
                ready = events[1].query()
                row["cuda_stream_interval_ms"] = (
                    events[0].elapsed_time(events[1]) if ready else None
                )
                row["cuda_event_ready"] = ready
        session = self.session
        slow = max(
            seconds,
            metadata.get("max_rank_update_seconds", 0),
            metadata.get("local_update_seconds", 0),
        ) > float(os.environ.get("B4_DIAG_SLOW_SECONDS", "20"))
        if slow or metadata.get("status") == "failed":
            session.write(
                "slow-steps.jsonl",
                dict(
                    event="slow_step",
                    step=self.step,
                    observed_host_seconds=seconds,
                    process_cpu_seconds=(time.process_time_ns() - self.started[1])
                    / 1e9,
                    thread_cpu_seconds=(time.thread_time_ns() - self.started[2]) / 1e9,
                    stages=self.rows,
                    recent_gc=list(session.recent_gc),
                    **metadata,
                ),
            )
        if self.step % 100 == 0:
            session.write(
                "summaries.jsonl",
                dict(
                    event="step_sample",
                    step=self.step,
                    observed_host_seconds=seconds,
                    stages=self.rows,
                    **metadata,
                ),
            )
        session.leave()


def timing_for(step, rank, device):
    return UpdateTiming(step, rank, device) if _session is not None else None


@contextmanager
def span(timing, stage, **metadata):
    token = None
    if timing is not None and stage == "forward_native_qwen_heads":
        token = _active_forward.set((timing, metadata))
    try:
        with timing.span(stage, **metadata) if timing is not None else nullcontext():
            yield
    finally:
        if token is not None:
            _active_forward.reset(token)


@contextmanager
def forward_substage(stage, **metadata):
    active = _active_forward.get()
    if active is None:
        yield
    else:
        timing, inherited = active
        with timing.span(stage, **dict(inherited, **metadata)):
            yield


def timed_forward(stage):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            with forward_substage(stage):
                return fn(*args, **kwargs)

        return wrapped

    return decorate


def gc_freeze_configuration():
    value = os.environ.get("B4_GC_FREEZE_BEFORE_TRAIN", "0")
    if value not in ("0", "1"):
        raise ValueError("B4_GC_FREEZE_BEFORE_TRAIN must be 0 or 1")
    return dict(
        enabled=value == "1",
        policy="collect2_then_freeze_once" if value == "1" else "normal",
        boundary="after_restore_and_startup_eval_before_epoch_loop",
    )


def apply_gc_freeze(rank, step, configuration):
    """Startup-only opt-in. Never disable GC or change thresholds."""
    record = dict(
        event="gc_freeze_boundary",
        rank=rank,
        pid=os.getpid(),
        step=step,
        utc_ns=time.time_ns(),
        monotonic_ns=time.monotonic_ns(),
        configuration=dict(configuration),
        gc_enabled=gc.isenabled(),
        counts_before=gc.get_count(),
        thresholds=gc.get_threshold(),
        frozen_before=gc.get_freeze_count(),
        applied=False,
    )
    if configuration["enabled"]:
        if not gc.isenabled():
            raise RuntimeError("GC freeze experiment requires GC already enabled")
        if gc.get_freeze_count():
            raise RuntimeError(
                "Refusing to layer experiment over an already frozen heap"
            )
        # Dispose of unreachable initialization/evaluation cycles before moving
        # surviving tracked objects to the permanent generation. Exactly once.
        started = clock()
        record["precollection_unreachable"] = gc.collect(2)
        record["collection_seconds"] = (time.monotonic_ns() - started[0]) / 1e9
        record["collection_process_cpu_seconds"] = (
            time.process_time_ns() - started[1]
        ) / 1e9
        started = clock()
        gc.freeze()
        record["freeze_seconds"] = (time.monotonic_ns() - started[0]) / 1e9
        record["freeze_process_cpu_seconds"] = (
            time.process_time_ns() - started[1]
        ) / 1e9
        record["applied"] = True
    record.update(
        counts_after=gc.get_count(),
        frozen_after=gc.get_freeze_count(),
        gc_enabled_after=gc.isenabled(),
    )
    # stdout is captured by the existing rank/console launcher. Session writes
    # additionally preserve per-rank configuration in compact diagnostics.
    print(json.dumps(record), flush=True)
    if _session is not None:
        _session.write("events.jsonl", record)
        _session.publish_requested.set()
    return record
