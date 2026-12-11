"""One run folder, one training job at a time, with a clean hand-over to a larger job.

Why: an 8-GPU node can take hours to free up while 4 GPUs are available now.  The trainer
gives the same updates on 1/2/4/8 GPUs and can resume on a different GPU count, so a smaller
job may hold the run until the larger one starts.  Two jobs must never write one run folder
at once; this file is the whole protocol (files under ``<run>/runs/``):

* ``owner.json``     who owns the run: ``{"id", "world"}``
* ``heartbeat``      touched every 20 s by the owner's rank 0 while it trains
* ``released.json``  written by an owner after its final checkpoint, when it steps aside

"Live" is never inferred from a recent heartbeat alone: a job that crashed or was preempted
seconds ago leaves a fresh heartbeat, and its Beaker retry can start within half a minute.
An owner counts as live only if its heartbeat is rewritten while the claimant watches.

Launcher (before it looks for a checkpoint), ``claim``:
  - live owner with at least as many GPUs  -> "yield": exit 0 and do nothing;
  - live owner with fewer GPUs             -> take over: write ``owner.json``, wait for that
    owner's ``released.json`` (or for its heartbeat to stop), then continue from its checkpoint;
  - no live owner                          -> own the run.
Trainer, after every update: if ``owner.json`` names another job, save a checkpoint, write
``released.json`` and stop.  No work is lost and no external guard process is needed.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

HEARTBEAT_SECONDS = 20
ALIVE_SECONDS = 150
POLL_SECONDS = 10


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _write(path, value):
    path = Path(path)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value) + "\n")
    os.replace(temporary, path)


def heartbeat_age(runs) -> float:
    try:
        return time.time() - (Path(runs) / "heartbeat").stat().st_mtime
    except OSError:
        return float("inf")


def _heartbeat_stamp(runs):
    try:
        return (Path(runs) / "heartbeat").stat().st_mtime_ns
    except OSError:
        return None


def proves_alive(runs, log=print) -> bool:
    """True once the heartbeat is rewritten while we watch; False if it stays as it is for
    ``ALIVE_SECONDS`` (the owner died: crash, preemption, node loss)."""
    first = _heartbeat_stamp(runs)
    deadline = time.time() + ALIVE_SECONDS
    announced = False
    while time.time() < deadline:
        time.sleep(min(POLL_SECONDS, HEARTBEAT_SECONDS / 4))
        now = _heartbeat_stamp(runs)
        if now is not None and now != first:
            return True
        if not announced and time.time() > deadline - ALIVE_SECONDS + 2 * HEARTBEAT_SECONDS:
            log("the recorded owner has not renewed its heartbeat yet; still watching")
            announced = True
    return False


def claim(runs, owner_id: str, world: int, log=print, takeover_timeout: float = 4 * 3600) -> str:
    """Returns "owner" (go ahead) or "yield" (a live job with at least as many GPUs has the run)."""
    runs = Path(runs)
    runs.mkdir(parents=True, exist_ok=True)
    current = _read(runs / "owner.json")
    live = (current is not None and current.get("id") != owner_id
            and heartbeat_age(runs) < ALIVE_SECONDS)
    if live and not proves_alive(runs, log):
        log(f"recorded owner {current['id']} left a recent heartbeat but is not running; "
            "continuing from its last checkpoint")
        live = False
    if live and int(current.get("world", 0)) >= world:
        log(f"run is owned by live job {current['id']} on {current.get('world')} GPUs; "
            f"this {world}-GPU job steps aside")
        return "yield"
    _write(runs / "owner.json", {"id": owner_id, "world": world, "claimed_at": time.time(),
                                 "previous": current.get("id") if live else None})
    if live:
        log(f"taking the run over from {current['id']} ({current.get('world')} GPUs); "
            "waiting for it to finish its update and save")
        deadline = time.time() + takeover_timeout
        while True:
            released = _read(runs / "released.json")
            if released and released.get("id") == current["id"] and released.get("to") == owner_id:
                log(f"previous owner released the run at step {released.get('step')}")
                break
            if heartbeat_age(runs) > ALIVE_SECONDS:
                log("previous owner stopped without releasing; continuing from its last checkpoint")
                break
            if time.time() > deadline:
                raise TimeoutError("previous owner neither released the run nor stopped")
            time.sleep(POLL_SECONDS)
    return "owner"


class Ownership:
    """Trainer side (rank 0): heartbeat while training, notice a take-over, release."""

    def __init__(self, runs, owner_id: str) -> None:
        self.runs = Path(runs)
        self.owner_id = owner_id
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, name="run-heartbeat", daemon=True)

    def _beat(self):
        path = self.runs / "heartbeat"
        while not self._stop.is_set():
            try:
                path.write_text(self.owner_id + "\n")
            except OSError:
                pass
            self._stop.wait(HEARTBEAT_SECONDS)

    def start(self):
        self._thread.start()

    def new_owner(self) -> str | None:
        """Id of the job that took the run over, or None while this job still owns it."""
        current = _read(self.runs / "owner.json")
        if current is None or current.get("id") == self.owner_id:
            return None
        return str(current.get("id"))

    def release(self, step: int, to: str) -> None:
        self._stop.set()
        _write(self.runs / "released.json", {"id": self.owner_id, "to": to, "step": step,
                                             "time": time.time()})
