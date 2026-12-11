"""Host-memory accounting, budgeting and high-water guarding for the single-node K1 arm.

Why this module exists
----------------------
The raw visual objects of this arm are large (mean 122.4 MiB, p99 557 MiB, max 1281 MiB per
``[T, S, 1024]`` bfloat16 object) and the node is bounded by a **cgroup v2** limit, not by the
2 TiB the host advertises in ``/proc/meminfo``.  ``free -h`` on this box reports the host, so
reading it would overstate the budget by ~8x.  Everything here is therefore sourced from the
process's own cgroup, with ``/proc`` used only for the per-process breakdown.

What counts against the limit (all of it, not just anonymous RSS)
---------------------------------------------------------------
``memory.current`` of a cgroup v2 charges **anon + file page cache + shmem + kernel**.  That
matters here specifically because ``safetensors.safe_open(...).get_tensor()`` returns an
**mmap-backed** tensor: the call itself is nearly free (measured: 877 MiB object in 0.033 s,
+0.4 MiB RSS) and the bytes only materialise when something touches the pages.  Those pages are
*file* pages charged to this cgroup.  They are reclaimable, so they do not by themselves cause
an OOM kill, but treating mmap as "zero memory" would be wrong: it shows up in
``memory.current``, it competes with the anonymous allocations that *can* OOM us, and a naive
reader that keeps thousands of mapped objects alive would push ``memory.current`` to the limit
and start thrashing CPFS.

So this module reports three separate numbers and never conflates them:

* ``anon``  -- anonymous bytes (the ones that OOM-kill us): tensors we materialised, the model,
  optimizer state, pinned buffers, Python heap.
* ``file``  -- reclaimable page cache, including every mmap'd cache object we touched.
* ``shmem`` -- ``/dev/shm``, i.e. DataLoader worker IPC.  Zero when ``num_workers == 0``.

The prefetch byte budget in :mod:`vtg.prefetch` is charged against *materialised* bytes, which
is the conservative choice: we count the full object size the moment it is admitted, before it
is read, so the queue blocks *before* the bytes exist rather than discovering the overrun after.

RSS vs PSS
----------
Summing ``RSS`` over a process tree double-counts shared pages (the model's copy-on-write pages,
every mapped shard).  ``PSS`` from ``/proc/<pid>/smaps_rollup`` divides shared pages by their
sharer count and is the honest per-tree figure, so both are recorded.  ``smaps_rollup`` is cheap
(one kernel-side walk) but not free; the sampler runs at 10-30 s intervals, not per step.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

GIB = 1024 ** 3


# --------------------------------------------------------------------------------- cgroup
def _cgroup_v2_dir() -> Path | None:
    """Resolve this process's cgroup v2 directory under the mounted hierarchy."""
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[0] == "0":
                relative = parts[2].lstrip("/")
                candidate = Path("/sys/fs/cgroup") / relative
                if candidate.is_dir():
                    return candidate
                # namespaced container: the mount root *is* our cgroup
                if Path("/sys/fs/cgroup/memory.max").exists():
                    return Path("/sys/fs/cgroup")
    except OSError:
        pass
    if Path("/sys/fs/cgroup/memory.max").exists():
        return Path("/sys/fs/cgroup")
    return None


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if text == "max":
        return -1
    try:
        return int(text)
    except ValueError:
        return None


def _read_keyed(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in path.read_text().splitlines():
            key, _, value = line.partition(" ")
            try:
                out[key] = int(value)
            except ValueError:
                continue
    except OSError:
        pass
    return out


class CgroupMemory:
    """cgroup v2 (with a v1 fallback) memory view for *this* process's cgroup.

    Walks to the nearest ancestor that actually declares a limit, because a container often
    leaves the leaf cgroup unlimited and enforces at a parent.
    """

    def __init__(self) -> None:
        self.version = 0
        self.dir: Path | None = None
        self.limit_bytes: int | None = None
        self.limit_source: str | None = None
        self.swap_max: int | None = None

        directory = _cgroup_v2_dir()
        if directory is not None:
            self.version = 2
            self.dir = directory
            node: Path | None = directory
            root = Path("/sys/fs/cgroup")
            while node is not None:
                value = _read_int(node / "memory.max")
                if value is not None and value > 0:
                    self.limit_bytes = value
                    self.limit_source = str(node / "memory.max")
                    break
                if node == root:
                    break
                node = node.parent if node.parent != node else None
            self.swap_max = _read_int(directory / "memory.swap.max")
        elif Path("/sys/fs/cgroup/memory/memory.limit_in_bytes").exists():
            self.version = 1
            self.dir = Path("/sys/fs/cgroup/memory")
            value = _read_int(self.dir / "memory.limit_in_bytes")
            # v1 uses a sentinel near 2^63 for "unlimited"
            if value is not None and 0 < value < (1 << 62):
                self.limit_bytes = value
                self.limit_source = str(self.dir / "memory.limit_in_bytes")

    # ------------------------------------------------------------------ live sample
    def sample(self) -> dict[str, Any]:
        if self.dir is None:
            return {"cgroup_version": 0}
        if self.version == 2:
            stat = _read_keyed(self.dir / "memory.stat")
            events = _read_keyed(self.dir / "memory.events")
            current = _read_int(self.dir / "memory.current")
            peak = _read_int(self.dir / "memory.peak")
            return {
                "cgroup_version": 2,
                "limit_bytes": self.limit_bytes,
                "current_bytes": current,
                # memory.peak only exists on newer kernels; None is reported honestly
                # rather than substituting current and calling it a peak.
                "peak_bytes": peak if (peak is not None and peak >= 0) else None,
                "anon_bytes": stat.get("anon"),
                "file_bytes": stat.get("file"),
                "shmem_bytes": stat.get("shmem"),
                "slab_bytes": stat.get("slab"),
                "inactive_file_bytes": stat.get("inactive_file"),
                "active_file_bytes": stat.get("active_file"),
                "pgmajfault": stat.get("pgmajfault"),
                "events": events,
                "swap_max": self.swap_max,
            }
        stat = _read_keyed(self.dir / "memory.stat")
        return {
            "cgroup_version": 1,
            "limit_bytes": self.limit_bytes,
            "current_bytes": _read_int(self.dir / "memory.usage_in_bytes"),
            "peak_bytes": _read_int(self.dir / "memory.max_usage_in_bytes"),
            "anon_bytes": stat.get("rss"),
            "file_bytes": stat.get("cache"),
            "shmem_bytes": stat.get("shmem"),
            "events": {"oom_kill": _read_keyed(self.dir / "memory.oom_control").get("oom_kill", 0)},
        }


# --------------------------------------------------------------------------- /proc view
def _proc_tree_pids(root_pid: int) -> list[int]:
    """The process and every descendant, via /proc/<pid>/task/*/children (cheap, no pgrep)."""
    pids = [root_pid]
    frontier = [root_pid]
    while frontier:
        pid = frontier.pop()
        task_dir = Path(f"/proc/{pid}/task")
        try:
            tasks = list(task_dir.iterdir())
        except OSError:
            continue
        for task in tasks:
            try:
                children = (task / "children").read_text().split()
            except OSError:
                continue
            for raw in children:
                try:
                    child = int(raw)
                except ValueError:
                    continue
                if child not in pids:
                    pids.append(child)
                    frontier.append(child)
    return pids


def process_tree_memory(root_pid: int | None = None) -> dict[str, Any]:
    """Sum RSS and PSS over the process tree.

    RSS is summed because it is what most tooling reports, but it double counts pages shared
    between the parent and its DataLoader workers.  PSS is the number to trust.
    """
    root_pid = os.getpid() if root_pid is None else root_pid
    pids = _proc_tree_pids(root_pid)
    rss = pss = pss_anon = pss_file = swap = 0
    counted = 0
    for pid in pids:
        rollup = Path(f"/proc/{pid}/smaps_rollup")
        got_pss = False
        try:
            for line in rollup.read_text().splitlines():
                key, _, value = line.partition(":")
                value = value.strip()
                if not value.endswith("kB"):
                    continue
                kb = int(value[:-2].strip())
                if key == "Rss":
                    rss += kb * 1024
                elif key == "Pss":
                    pss += kb * 1024
                    got_pss = True
                elif key == "Pss_Anon":
                    pss_anon += kb * 1024
                elif key == "Pss_File":
                    pss_file += kb * 1024
                elif key == "Swap":
                    swap += kb * 1024
            if got_pss:
                counted += 1
        except OSError:
            continue
    return {
        "pids": len(pids),
        "pids_measured": counted,
        "rss_sum_bytes": rss,
        "pss_sum_bytes": pss,
        "pss_anon_bytes": pss_anon,
        "pss_file_bytes": pss_file,
        "swap_bytes": swap,
    }


def meminfo_available() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("MemTotal", "MemFree", "MemAvailable", "Shmem", "SwapTotal", "SwapFree"):
                out[key] = int(value.strip().split()[0]) * 1024
    except OSError:
        pass
    return out


def dev_shm_bytes() -> dict[str, int]:
    """/dev/shm usage and capacity.  Non-zero here means DataLoader worker IPC."""
    try:
        stat = os.statvfs("/dev/shm")
    except OSError:
        return {}
    total = stat.f_blocks * stat.f_frsize
    free = stat.f_bavail * stat.f_frsize
    return {"shm_total_bytes": total, "shm_used_bytes": total - free}


def cpu_allowance() -> dict[str, Any]:
    """Effective CPU budget: min(affinity width, cgroup quota)."""
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = os.cpu_count() or 1
    quota_cpus: float | None = None
    quota_source = None
    directory = _cgroup_v2_dir()
    if directory is not None:
        node: Path | None = directory
        root = Path("/sys/fs/cgroup")
        while node is not None:
            try:
                text = (node / "cpu.max").read_text().split()
            except OSError:
                text = []
            if len(text) == 2 and text[0] != "max":
                quota_cpus = int(text[0]) / int(text[1])
                quota_source = str(node / "cpu.max")
                break
            if node == root:
                break
            node = node.parent if node.parent != node else None
    effective = affinity if quota_cpus is None else min(affinity, quota_cpus)
    return {
        "affinity_cpus": affinity,
        "cgroup_quota_cpus": quota_cpus,
        "cgroup_quota_source": quota_source,
        "effective_cpus": effective,
        "os_cpu_count": os.cpu_count(),
    }


# ------------------------------------------------------------------------------- budget
class HostMemoryBudget:
    """Turns the measured cgroup limit into an explicit byte budget with a written-down basis.

    ``working_fraction`` is the share of the *effective* limit this experiment's whole process
    tree aims to occupy; the remainder is reserved for the OS, page-cache churn and the
    transient CPU copy that ``torch.save`` makes of the model + optimizer state.  It is a
    ceiling we stay under, not a target to fill.
    """

    def __init__(
        self,
        working_fraction: float = 0.68,
        prefetch_fraction_of_working: float = 0.25,
        high_water_fraction: float = 0.85,
        hard_water_fraction: float = 0.92,
    ) -> None:
        self.cgroup = CgroupMemory()
        info = meminfo_available()
        self.host_total_bytes = info.get("MemTotal", 0)
        limits = [value for value in (self.cgroup.limit_bytes, self.host_total_bytes) if value]
        # The smaller real limit wins.  On this node the cgroup (256 GiB) is ~8x smaller than
        # the host MemTotal (2 TiB), which is exactly why /proc/meminfo must not be the source.
        self.effective_limit_bytes = min(limits) if limits else 0
        self.limit_source = (
            self.cgroup.limit_source
            if self.cgroup.limit_bytes and self.cgroup.limit_bytes == self.effective_limit_bytes
            else "/proc/meminfo:MemTotal"
        )
        self.working_fraction = float(working_fraction)
        self.working_target_bytes = int(self.effective_limit_bytes * self.working_fraction)
        self.prefetch_budget_bytes = int(
            self.working_target_bytes * float(prefetch_fraction_of_working)
        )
        self.high_water_bytes = int(self.effective_limit_bytes * float(high_water_fraction))
        self.hard_water_bytes = int(self.effective_limit_bytes * float(hard_water_fraction))
        self.startup = self.cgroup.sample()
        self.startup_current_bytes = self.startup.get("current_bytes") or 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cgroup_version": self.cgroup.version,
            "cgroup_limit_bytes": self.cgroup.limit_bytes,
            "cgroup_limit_gib": (self.cgroup.limit_bytes or 0) / GIB,
            "cgroup_limit_source": self.cgroup.limit_source,
            "cgroup_swap_max": self.cgroup.swap_max,
            "host_meminfo_memtotal_bytes": self.host_total_bytes,
            "host_meminfo_memtotal_gib": self.host_total_bytes / GIB,
            "effective_limit_bytes": self.effective_limit_bytes,
            "effective_limit_gib": self.effective_limit_bytes / GIB,
            "effective_limit_source": self.limit_source,
            "working_fraction": self.working_fraction,
            "working_target_bytes": self.working_target_bytes,
            "working_target_gib": self.working_target_bytes / GIB,
            "prefetch_budget_bytes": self.prefetch_budget_bytes,
            "prefetch_budget_gib": self.prefetch_budget_bytes / GIB,
            "high_water_bytes": self.high_water_bytes,
            "high_water_gib": self.high_water_bytes / GIB,
            "hard_water_bytes": self.hard_water_bytes,
            "hard_water_gib": self.hard_water_bytes / GIB,
            "startup_cgroup_current_bytes": self.startup_current_bytes,
            "startup_cgroup_current_gib": self.startup_current_bytes / GIB,
            "startup_free_headroom_gib": (
                self.effective_limit_bytes - self.startup_current_bytes
            ) / GIB,
            "cpu": cpu_allowance(),
            "dev_shm": dev_shm_bytes(),
        }


# ------------------------------------------------------------------------------ sampler
class MemorySampler:
    """Background sampler writing one JSONL row every ``interval`` seconds.

    Also latches peaks and exposes :meth:`water_state`, which the training loop polls at
    optimizer-update boundaries to decide whether to shed prefetch or to checkpoint and exit.
    Nothing here kills the process: the loop owns that decision so it can stop at an update
    boundary with a consistent checkpoint instead of dying mid-window.
    """

    def __init__(
        self,
        path: str | Path,
        budget: HostMemoryBudget,
        interval: float = 15.0,
        torch_module=None,
    ) -> None:
        self.path = Path(path)
        self.budget = budget
        self.interval = float(interval)
        self._torch = torch_module
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.peak: dict[str, int] = {
            "cgroup_current_bytes": 0,
            "cgroup_anon_bytes": 0,
            "cgroup_file_bytes": 0,
            "shm_used_bytes": 0,
            "rss_sum_bytes": 0,
            "pss_sum_bytes": 0,
        }
        self.last: dict[str, Any] = {}
        self.samples = 0
        self.extra_provider = None  # callable -> dict, e.g. prefetch queue stats

    def start(self) -> None:
        if self._thread is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name="mem-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def sample_once(self) -> dict[str, Any]:
        row: dict[str, Any] = {"time_unix": time.time()}
        cgroup = self.budget.cgroup.sample()
        row["cgroup"] = cgroup
        row["proc"] = process_tree_memory()
        row["shm"] = dev_shm_bytes()
        row["meminfo"] = meminfo_available()
        if self._torch is not None and self._torch.cuda.is_available():
            row["gpu"] = {
                "allocated_bytes": self._torch.cuda.memory_allocated(),
                "reserved_bytes": self._torch.cuda.memory_reserved(),
                "max_allocated_bytes": self._torch.cuda.max_memory_allocated(),
                "max_reserved_bytes": self._torch.cuda.max_memory_reserved(),
            }
        if self.extra_provider is not None:
            try:
                row["prefetch"] = self.extra_provider()
            except Exception as error:  # never let instrumentation kill training
                row["prefetch_error"] = repr(error)
        with self._lock:
            self.samples += 1
            self.last = row
            self.peak["cgroup_current_bytes"] = max(
                self.peak["cgroup_current_bytes"], cgroup.get("current_bytes") or 0
            )
            self.peak["cgroup_anon_bytes"] = max(
                self.peak["cgroup_anon_bytes"], cgroup.get("anon_bytes") or 0
            )
            self.peak["cgroup_file_bytes"] = max(
                self.peak["cgroup_file_bytes"], cgroup.get("file_bytes") or 0
            )
            self.peak["shm_used_bytes"] = max(
                self.peak["shm_used_bytes"], row["shm"].get("shm_used_bytes", 0)
            )
            self.peak["rss_sum_bytes"] = max(
                self.peak["rss_sum_bytes"], row["proc"].get("rss_sum_bytes", 0)
            )
            self.peak["pss_sum_bytes"] = max(
                self.peak["pss_sum_bytes"], row["proc"].get("pss_sum_bytes", 0)
            )
        return row

    def _run(self) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            while not self._stop.is_set():
                try:
                    row = self.sample_once()
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                except Exception as error:
                    try:
                        handle.write(json.dumps({"sampler_error": repr(error)}) + "\n")
                        handle.flush()
                    except Exception:
                        pass
                self._stop.wait(self.interval)

    # ------------------------------------------------------------------ water marks
    def water_state(self) -> tuple[str, dict[str, Any]]:
        """``('ok'|'high'|'hard', detail)`` based on the most recent sample.

        ``anon`` is what actually OOM-kills the cgroup, so it is compared against the water
        marks directly.  ``current`` (anon + reclaimable file cache) is reported alongside but
        deliberately does not by itself trigger a stop: with an mmap-based reader
        ``current`` sits near the limit *by design* and the kernel simply reclaims.
        """
        with self._lock:
            last = dict(self.last)
        cgroup = last.get("cgroup") or {}
        anon = cgroup.get("anon_bytes")
        shmem = cgroup.get("shmem_bytes") or 0
        if anon is None:
            proc = last.get("proc") or {}
            anon = proc.get("pss_anon_bytes") or 0
        charged = int(anon) + int(shmem)
        detail = {
            "anon_plus_shmem_bytes": charged,
            "anon_plus_shmem_gib": charged / GIB,
            "cgroup_current_bytes": cgroup.get("current_bytes"),
            "high_water_gib": self.budget.high_water_bytes / GIB,
            "hard_water_gib": self.budget.hard_water_bytes / GIB,
            "oom_events": (cgroup.get("events") or {}).get("oom_kill"),
        }
        if not last:
            return "ok", detail
        if charged >= self.budget.hard_water_bytes:
            return "hard", detail
        if charged >= self.budget.high_water_bytes:
            return "high", detail
        return "ok", detail

    def summary(self) -> dict[str, Any]:
        with self._lock:
            peak = dict(self.peak)
            samples = self.samples
        return {
            "samples": samples,
            "peak_cgroup_current_gib": peak["cgroup_current_bytes"] / GIB,
            "peak_cgroup_anon_gib": peak["cgroup_anon_bytes"] / GIB,
            "peak_cgroup_file_gib": peak["cgroup_file_bytes"] / GIB,
            "peak_dev_shm_gib": peak["shm_used_bytes"] / GIB,
            "peak_rss_sum_gib": peak["rss_sum_bytes"] / GIB,
            "peak_pss_sum_gib": peak["pss_sum_bytes"] / GIB,
            "peak_bytes": peak,
        }


def classify_exception(error: BaseException) -> str:
    """Distinguish the failure modes the supervisor must not blindly retry.

    A CUDA OOM is often survivable by shrinking the microbatch; a cgroup OOM kill arrives as
    SIGKILL and is never seen here at all (hence the guard); ``/dev/shm`` exhaustion and CPFS
    I/O errors need different handling, and lumping them together is how a supervisor ends up
    restarting the same doomed configuration forever.
    """
    text = f"{type(error).__name__}: {error}"
    lowered = text.lower()
    if "cuda out of memory" in lowered or "cublas_status_alloc_failed" in lowered:
        return "CUDA_OOM"
    if "no space left on device" in lowered and "/dev/shm" in lowered:
        return "SHM_FULL"
    if "unable to write to file </torch_" in lowered or "shared memory" in lowered:
        return "SHM_FULL"
    if isinstance(error, MemoryError) or "cannot allocate memory" in lowered:
        return "HOST_OOM"
    if isinstance(error, OSError) and getattr(error, "errno", None) in (5, 28, 30, 116, 117):
        return "IO_ERROR"
    if "safetensors" in lowered or "input/output error" in lowered:
        return "IO_ERROR"
    return "OTHER"
