"""Portable CPU/memory budgets for independent bounded evaluation workers."""

import math
import os
from pathlib import Path


def available_resources():
    affinity = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    cpus = float(affinity)
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    # Root-mounted containers expose their own cgroup here. On host-mounted v2,
    # also inspect the process cgroup and its ancestors for tighter limits.
    roots = {Path("/sys/fs/cgroup")}
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                current = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
                if current.is_dir():
                    while current != Path("/sys/fs"):
                        roots.add(current)
                        current = current.parent
    except OSError:
        pass
    for root in roots:
        try:
            quota, period = (root / "cpu.max").read_text().split()
            if quota != "max":
                cpus = min(cpus, int(quota) / int(period))
        except (OSError, ValueError):
            pass
        try:
            value = (root / "memory.max").read_text().strip()
            if value != "max":
                memory = min(memory, int(value))
        except (OSError, ValueError):
            pass
    # Legacy cgroup v1 installations.
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            cpus = min(cpus, quota / period)
    except (OSError, ValueError):
        pass
    try:
        memory = min(
            memory, int(Path("/sys/fs/cgroup/memory/memory.limit_in_bytes").read_text())
        )
    except (OSError, ValueError):
        pass
    return {
        "cpu_affinity": affinity,
        "cpu_quota": cpus,
        "cpu_budget": max(1, math.floor(cpus)),
        "memory_budget_gb": memory / 1024**3,
    }


def resolve_resources(workers=None, occ_threads=1, cpu_budget=None, memory_gb=6):
    detected = available_resources()
    budget = cpu_budget if cpu_budget is not None else detected["cpu_budget"]
    if budget < 1 or occ_threads < 1 or memory_gb < 1:
        raise ValueError("CPU budget, OCC threads and worker memory must be positive")
    if budget > detected["cpu_budget"]:
        raise ValueError(
            "CPU budget exceeds detected allocation; configure the job allocation first"
        )
    capacity = min(
        budget // occ_threads, int(detected["memory_budget_gb"] // memory_gb)
    )
    if capacity < 1:
        raise ValueError("Per-worker thread/memory request exceeds available budget")
    selected = capacity if workers is None else workers
    if not 1 <= selected <= capacity:
        raise ValueError(
            f"workers must be 1..{capacity} for this CPU/thread/memory budget"
        )
    return {
        **detected,
        "cpu_budget": budget,
        "workers": selected,
        "occ_threads": occ_threads,
        "memory_gb": memory_gb,
        "maximum_worker_threads": selected * occ_threads,
    }
