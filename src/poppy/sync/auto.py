"""Auto-sync: a bidirectional `pull-then-push` after every local write and at session start.

Design:

  trigger(poppy_dir)             — fast, called at every write site.
      1. Check config; bail if auto_sync != "on" or no trags_api_key.
      2. Touch a "pending" flag (atomic). Any newer write resets it.
      3. Spawn a detached worker (`poppy sync _auto-worker`) and return.
         If a worker is already running it'll see the pending flag on
         its next loop iteration; if not, the new worker picks it up.

  trigger_at_session_start(...)  — the same, for a session that just opened, so
      changes made on another device arrive without a local write. Sessions
      opened together share one sync.

  run_worker(poppy_dir)          — invoked by the hidden CLI subcommand.
      1. Non-blocking flock on ~/.poppy/sync.lock. If held, exit (another
         worker is running; it'll observe our pending flag).
      2. Loop:
           - if `pending` doesn't exist, break.
           - delete `pending` (any new write re-touches it).
           - sleep DEBOUNCE_S to coalesce bursts.
           - run `sync.sync()` (pull-then-push); log to sync-worker.log.
         Each round reads the settings again, and every request asks whether
         this machine is still connected, so turning sync off stops a worker
         that is already running. `wait_for_worker` waits until it has.
      3. Release and close lock.
      4. If the loop ended with no pending work, check once for a new flag;
         re-acquire and drain with the remaining round budget if it is set.
         Limit handoff passes. Work still pending after the round budget
         waits for the next write to spawn a new worker.

The trigger MUST NEVER raise — write paths swallow exceptions defensively.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from poppy.paths import ensure_poppy_dir

PENDING_FILENAME = "sync.pending"
LOCK_FILENAME = "sync.lock"
SESSION_START_FILENAME = "sync.session-start"
LOG_FILENAME = "sync-worker.log"
# Subprocess stdout/stderr (model-load chatter, tracebacks) goes here so the
# structured LOG_FILENAME stays parseable. Capped at MAX_RAW_LOG_BYTES.
RAW_LOG_FILENAME = "sync-worker.raw.log"
MAX_RAW_LOG_BYTES = 1 * 1024 * 1024  # 1 MB rolling truncate
MAX_HANDOFF_PASSES = 32
# How long turning sync off waits for a running worker. The longest it does without
# asking whether it may go on is one request, or a pause the server asked for (60 s).
STOP_TIMEOUT_S = 120.0

# Coalesce bursts of writes. Long enough to absorb a consolidate() that
# inserts ~10 facts back-to-back, short enough to feel "automatic".
DEBOUNCE_S = float(os.environ.get("POPPY_AUTOSYNC_DEBOUNCE", "1.0"))

# Sessions opened within this many seconds of each other share one sync.
SESSION_START_INTERVAL_S = 30.0


def _is_enabled(poppy_dir: Path) -> bool:
    """Whether auto-sync should fire for this poppy_dir."""
    if os.environ.get("POPPY_AUTOSYNC_DISABLE") == "1":
        return False
    try:
        from poppy.config import load_config, resolve_trags_api_key

        cfg = load_config(poppy_dir)
    except Exception:
        return False
    if cfg.auto_sync != "on":
        return False
    if not resolve_trags_api_key(cfg):
        return False
    return True


def _touch_pending(poppy_dir: Path) -> None:
    ensure_poppy_dir(poppy_dir)
    (poppy_dir / PENDING_FILENAME).touch()


def _open_raw_log(poppy_dir: Path):
    """Open the raw stdout/stderr sink, truncating if it has grown unbounded.

    Model-load reports and tracebacks land here so the structured LOG_FILENAME
    keeps one entry per line.
    """
    raw_path = poppy_dir / RAW_LOG_FILENAME
    try:
        if raw_path.exists() and raw_path.stat().st_size > MAX_RAW_LOG_BYTES:
            # Keep the most recent quarter — cheap rolling truncate.
            with open(raw_path, "rb") as f:
                f.seek(-MAX_RAW_LOG_BYTES // 4, 2)
                tail = f.read()
            with open(raw_path, "wb") as f:
                f.write(b"... (truncated)\n")
                f.write(tail)
    except OSError:
        pass
    try:
        return open(raw_path, "ab")
    except OSError:
        return subprocess.DEVNULL  # type: ignore[return-value]


def _spawn_worker(poppy_dir: Path) -> None:
    """Spawn `poppy sync _auto-worker` detached. Best effort."""
    from poppy.mcp_server.lifecycle import resolve_poppy_executable

    poppy_bin = resolve_poppy_executable()
    raw_fd = _open_raw_log(poppy_dir)
    env = {**os.environ, "POPPY_DIR": str(poppy_dir)}
    try:
        subprocess.Popen(
            [poppy_bin, "sync", "_auto-worker"],
            stdin=subprocess.DEVNULL,
            stdout=raw_fd,
            stderr=raw_fd,
            start_new_session=True,
            close_fds=True,
            env=env,
        )
    except OSError as exc:
        _log(poppy_dir, f"sync worker spawn failed: executable={poppy_bin!r}: {exc!r}")
    finally:
        if raw_fd is not subprocess.DEVNULL:
            try:
                raw_fd.close()
            except Exception:
                pass


def trigger(poppy_dir: Path, *, _spawn=None) -> bool:
    """Mark sync pending and (best effort) spawn a worker.

    Returns True if a sync was triggered, False if disabled/misconfigured.
    Never raises — write paths call this for its side effects only.
    """
    spawn = _spawn if _spawn is not None else _spawn_worker
    try:
        if not _is_enabled(poppy_dir):
            return False
        _touch_pending(poppy_dir)
        spawn(poppy_dir)
        return True
    except Exception:
        return False


def trigger_at_session_start(poppy_dir: Path, *, _spawn=None) -> bool:
    """``trigger``, unless another session did this moments ago. Never raises.

    The pending flag alone does not cover that: a worker clears it before its
    round, so the next session would set it again and cause a second round.
    """
    try:
        if not _is_enabled(poppy_dir):
            return False
        ensure_poppy_dir(poppy_dir)
        with open(poppy_dir / SESSION_START_FILENAME, "a+") as stamp:
            # Held only for the check, so a session that finds it taken was opened
            # at the same moment as the one that is starting the sync.
            fcntl.flock(stamp, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stamp.seek(0)
            last = stamp.read().strip()
            # A time in the future comes from a clock that was set back since.
            if last and 0 <= time.time() - float(last) < SESSION_START_INTERVAL_S:
                return False
            stamp.truncate(0)
            stamp.write(str(time.time()))
        return trigger(poppy_dir, _spawn=_spawn)
    except Exception:
        return False


def _log(poppy_dir: Path, msg: str) -> None:
    try:
        log_path = poppy_dir / LOG_FILENAME
        ts = datetime.now(timezone.utc).isoformat()
        with open(log_path, "a") as f:
            f.write(f"[{ts}] {msg}\n")
    except Exception:
        pass


def _do_sync(poppy_dir: Path) -> dict:
    """Run a single bidirectional sync round (pull-then-push).

    Pull first so any incoming deletes/edits land before we re-upload the
    resulting tombstones; matches `poppy sync run` semantics.
    """
    from poppy.config import load_config, resolve_trags_api_key
    from poppy.runtime import get_engine
    from poppy.sync import TragsClient, connection_check
    from poppy.sync import sync as do_sync
    from poppy.sync.choice import SyncChoiceError
    from poppy.sync.client import SyncStoppedError, TragsAuthError, auth_error_message
    from poppy.sync.state import clear_resolved_errors, get_remote, load, record_error
    from poppy.tombstones import TombstoneStore

    may_send = connection_check(poppy_dir, automatic=True)
    cfg = load_config(poppy_dir)
    # A worker can start after auto-sync was turned off, from a write just before it.
    if cfg.auto_sync != "on":
        return {"skipped": "auto_sync_off"}
    api_key = resolve_trags_api_key(cfg)
    if not api_key:
        return {"skipped": "no_api_key"}
    engine = get_engine(poppy_dir)
    tombstones = TombstoneStore(poppy_dir / "memories.db")
    client = TragsClient(base_url=cfg.trags_api_url, api_key=api_key, may_send=may_send)
    # Snapshot the error-slot generations this cycle starts with so a clean sync
    # clears only what it saw — not a failure recorded concurrently mid-cycle
    # (a newer generation, even with identical text).
    gens_at_start = dict(get_remote(load(poppy_dir), cfg.trags_api_url).error_gens)
    try:
        with client:
            res = do_sync(
                engine=engine,
                tombstones=tombstones,
                client=client,
                poppy_dir=poppy_dir,
                dry_run=False,
            )
    except SyncStoppedError:
        return {"skipped": "disconnected"}
    except SyncChoiceError:
        # Retrying can't repair it. `poppy sync status` says what to run.
        return {"skipped": "sync_choice_unreadable"}
    except TragsAuthError as exc:
        # Persist the failure so `sync status` shows it, then re-raise so the
        # worker stops instead of retrying a key the server keeps rejecting.
        record_error(poppy_dir, cfg.trags_api_url, auth_error_message(exc), source="auth")
        raise
    # Only a FULLY clean cycle clears the banner. A cycle that still has push or
    # pull errors (a 409/500 on a row, a mid-pagination hiccup) synced nothing
    # for that row, so `push()` recorded the failure — keep it, or `sync status`
    # would look healthy while the row stays stuck until the next local write.
    total_errors = res.pull.errors + res.push.errors
    if total_errors == 0:
        # A fully-clean cycle: compare-and-clear only the slots this cycle
        # observed and whose generation is unchanged; a failure a concurrent CLI
        # sync recorded mid-cycle (newer generation) survives.
        clear_resolved_errors(poppy_dir, cfg.trags_api_url, tuple(gens_at_start), gens_at_start)
    summary = {
        "pull_live": res.pull.applied_live,
        "pull_tombstones": res.pull.applied_tombstones,
        "pull_skipped": res.pull.skipped_stale,
        "push_live": res.push.sent_live,
        "push_tombstones": res.push.sent_tombstones,
        "errors": total_errors,
    }
    if res.push.needs_answer:
        summary["uploads"] = "waiting for `poppy sync choose`"
    return summary


_DrainStop = Literal["pending_absent", "auth_stop", "quota_stop", "generic_failure_rearmed", "budget_exhausted"]


def _drain_pending(poppy_dir: Path, *, rounds: int, max_rounds: int) -> tuple[_DrainStop, int]:
    """Report the stop reason and total rounds used; caller holds both writer locks."""
    from poppy.sync.client import TragsAuthError, TragsQuotaError

    pending_path = poppy_dir / PENDING_FILENAME
    stop_reason: _DrainStop = "pending_absent"
    while rounds < max_rounds:
        if not pending_path.exists():
            return stop_reason, rounds
        try:
            pending_path.unlink()
        except FileNotFoundError:
            pass
        # Coalesce: any writes during this sleep re-touch pending.
        if DEBOUNCE_S > 0:
            time.sleep(DEBOUNCE_S)
        rounds += 1
        stop_reason = "pending_absent"
        try:
            summary = _do_sync(poppy_dir)
            if summary.get("errors"):
                # Some rows failed (recorded by `push()`); don't claim a
                # clean sync. The frozen watermark retries them later.
                _log(poppy_dir, f"sync incomplete {json.dumps(summary)}")
            else:
                _log(poppy_dir, f"sync ok {json.dumps(summary)}")
        except TragsQuotaError as exc:
            stop_reason = "quota_stop"
            # The account hit its memory cap. Live CREATES stay 402'd, but
            # a `forget` (tombstone) or an edit-to-synced queued MID-CYCLE
            # is NOT quota-gated and must still flush this run, otherwise
            # the deletion waits for the next trigger and, after tombstone
            # retention, is lost. Re-drain WHILE `pending` is set at the
            # end of a pass: it was cleared at pass start and is only
            # re-set by NEW external work, so a newly-queued tombstone
            # earns another pass (drains it -> pending clears -> loop
            # ends), while quota-blocked creates from a prior snapshot
            # never set pending and so cannot spin. `max_rounds` remains a
            # safety belt.
            _log(poppy_dir, f"sync stopped: quota exceeded: {exc}")
            if getattr(exc, "transport_retry", False):
                # Quota is terminal for the worker, but a row (especially
                # a tombstone/deletion) transport-failed this cycle and
                # still needs a retry, re-arm so the drain below runs
                # again and re-attempts it. Independent of the cap.
                _touch_pending(poppy_dir)
            if pending_path.exists():
                continue
            return stop_reason, rounds
        except TragsAuthError as exc:
            # A revoked/invalid key will not fix itself by retrying, so
            # stop the worker and do NOT re-arm the pending flag,
            # otherwise every write spins this loop up to max_rounds with
            # backoff, invisibly. `_do_sync` recorded the error;
            # `poppy sync status` surfaces it. A fresh `poppy setup trags`
            # re-arms sync.
            _log(poppy_dir, f"sync stopped: auth failed: {exc!r}")
            return "auth_stop", rounds
        except Exception as exc:
            _log(poppy_dir, f"sync failed: {exc!r}")
            # Re-arm so a later trigger retries. Backoff prevents tight loop.
            _touch_pending(poppy_dir)
            time.sleep(min(2 ** (rounds - 1), 30))
            # A retry flag removed during backoff must not prompt a handoff.
            stop_reason = "generic_failure_rearmed"
    if pending_path.exists():
        _log(
            poppy_dir,
            f"sync stopped: round budget exhausted ({max_rounds}); work still pending; "
            "worker stops, the next write starts a new one",
        )
    return "budget_exhausted", rounds


def wait_for_worker(poppy_dir: Path, *, timeout_s: float = STOP_TIMEOUT_S) -> bool:
    """Wait until no worker holds the sync lock. False when one still does after ``timeout_s``.

    Called after sync was turned off. A worker that starts later reads the new
    settings and does nothing, so True means that no upload can follow.
    """
    lock_path = poppy_dir / LOCK_FILENAME
    if not lock_path.exists():
        return True
    deadline = time.monotonic() + timeout_s
    with open(lock_path, "a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    return False
            time.sleep(0.1)


def run_worker(poppy_dir: Path, *, max_rounds: int = 32) -> None:
    """Drain pending writes, checking for a handoff after releasing the flock."""
    from poppy import writers

    ensure_poppy_dir(poppy_dir)
    pending_path = poppy_dir / PENDING_FILENAME
    lock_path = poppy_dir / LOCK_FILENAME
    rounds = 0
    handoff_passes = 0

    while True:
        lock_fd = open(lock_path, "w")
        try:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                # Another worker owns the pending work.
                return

            # Register as a live writer so encryption cannot migrate under sync.
            # Each acquired lock gets a fresh registration.
            with writers.registered(poppy_dir, "sync"):
                stop_reason, rounds = _drain_pending(poppy_dir, rounds=rounds, max_rounds=max_rounds)
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                lock_fd.close()
            except Exception:
                pass

        # A write may have arrived after the last absence check while its worker
        # still saw our lock held. Check only after releasing and closing it.
        # Auth, quota and budget stops, and deliberately re-armed failures,
        # wait for the next trigger.
        if stop_reason != "pending_absent":
            return
        if not pending_path.exists():
            return
        if handoff_passes >= MAX_HANDOFF_PASSES:
            _log(poppy_dir, f"sync stopped: handoff pass limit reached ({MAX_HANDOFF_PASSES})")
            return
        handoff_passes += 1
        _log(poppy_dir, f"sync handoff pass {handoff_passes} started")
