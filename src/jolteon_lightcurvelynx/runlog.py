"""Run logs you can follow while a job runs.

Every script calls ``start_log(name)``, which writes ``logs/<name>_<YYYYmmdd-HHMMSS>.log`` in the repo
and points ``logs/<name>_latest.log`` at it, so a run can be followed with

    tail -f logs/<name>_latest.log

Each log starts with the command line, PID (to stop the run: ``kill <pid>``), Python executable and
git commits, has progress lines with elapsed time and ETA, and ends with ``DONE in ...``,
``FAILED after ...`` plus the traceback, or ``STOPPED by signal ...`` (``kill <pid>``). Lines are flushed immediately. Messages also go to stdout.

Standard library only, so scripts running in the ``slsim`` env can import it from ``src/``.
"""

import atexit
import contextlib
import io
import logging
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = REPO_ROOT / "logs"


class _FlushingFileHandler(logging.FileHandler):
    def emit(self, record):
        super().emit(record)
        self.flush()


def _git_commit(path: Path) -> str:
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "?"
    except (OSError, subprocess.SubprocessError):
        return "?"


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s" if m else f"{s}s"


def start_log(name: str) -> logging.Logger:
    """Open the run log ``logs/<name>_<timestamp>.log`` (and ``_latest`` link); return its logger."""
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"{name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    latest = LOG_DIR / f"{name}_latest.log"
    with contextlib.suppress(OSError):
        latest.unlink(missing_ok=True)
        latest.symlink_to(path.name)

    logger = logging.getLogger(f"run.{name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers = [_FlushingFileHandler(path), logging.StreamHandler(sys.stdout)]
    for h in handlers:
        h.setFormatter(fmt)
    logger.handlers = handlers

    logger.info("START  %s", " ".join(sys.argv))
    logger.info("pid %d | %s | repo %s, lightcurvelynx %s", os.getpid(), sys.executable,
                _git_commit(REPO_ROOT), _git_commit(REPO_ROOT / "lightcurvelynx"))
    logger.info("log: %s  (follow: tail -f %s)", path, latest)

    t0, state = time.time(), {"failed": False}
    previous_hook = sys.excepthook

    def excepthook(exc_type, exc, tb):
        state["failed"] = True
        logger.error("FAILED after %s: %s: %s", _duration(time.time() - t0), exc_type.__name__, exc, exc_info=(exc_type, exc, tb))
        previous_hook(exc_type, exc, tb)

    def at_exit():
        if not state["failed"]:
            logger.info("DONE in %s", _duration(time.time() - t0))

    def on_signal(signum, frame):
        state["failed"] = True  # suppress the DONE line
        logger.warning("STOPPED by signal %s after %s", signal.Signals(signum).name, _duration(time.time() - t0))
        raise SystemExit(128 + signum)

    sys.excepthook = excepthook
    atexit.register(at_exit)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_signal)
    return logger


class Progress:
    """Log ``label: k/total (pct), elapsed, ETA`` as work completes."""

    def __init__(self, logger: logging.Logger, total: int, label: str, every: int = 1):
        self.logger, self.total, self.label, self.every = logger, total, label, max(1, every)
        self.done, self.t0 = 0, time.time()

    def step(self, n: int = 1, note: str = ""):
        before, self.done = self.done, self.done + n
        if self.done // self.every == before // self.every and self.done < self.total:
            return
        elapsed = time.time() - self.t0
        eta = elapsed / self.done * (self.total - self.done) if self.done else float("nan")
        self.logger.info("%s: %d/%d (%.0f%%), elapsed %s, ETA %s%s", self.label, self.done, self.total,
                         100.0 * self.done / self.total, _duration(elapsed), _duration(eta), f" | {note}" if note else "")


class _TqdmToLog(io.TextIOBase):
    """A stand-in for stderr that turns tqdm progress bars into log lines (at most one per
    ``interval`` seconds, plus the final one) and passes everything else to the real stderr."""

    def __init__(self, logger, real, interval):
        self.logger, self.real, self.interval = logger, real, interval
        self.last, self.buffer, self.pending, self.logged = 0.0, "", None, None

    def write(self, text):
        self.buffer += text
        *parts, self.buffer = self.buffer.replace("\r", "\n").split("\n")
        for part in (p.strip() for p in parts):
            if not part:
                continue
            if "%|" in part:  # a tqdm bar
                if part == self.logged:  # tqdm repeats its final line on close
                    continue
                self.pending = part
                if time.time() - self.last >= self.interval or "100%|" in part:
                    self.logger.info("progress: %s", part)
                    self.last, self.pending, self.logged = time.time(), None, part
            else:
                self.real.write(part + "\n")
        return len(text)

    def flush(self):
        self.real.flush()

    def close_out(self):
        if self.pending:
            self.logger.info("progress: %s", self.pending)


@contextlib.contextmanager
def tqdm_progress_to_log(logger: logging.Logger, interval: float = 20.0):
    """Within this block, tqdm progress bars printed to stderr become periodic log lines."""
    real = sys.stderr
    stream = _TqdmToLog(logger, real, interval)
    sys.stderr = stream
    try:
        yield
    finally:
        stream.close_out()
        sys.stderr = real
