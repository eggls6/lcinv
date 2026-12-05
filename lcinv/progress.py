"""Progress reports of the pipeline scripts and a live status line for the batch runner.

The scripts (`run_inversion.py`, `run_hybrid.py`, `lcinv.setup_data`) call `emit` at the
milestones of a run: geometry station i of n, the period search, nested sampling, spin state i
of n of the hybrid layer, ... `emit` prints nothing unless the environment variable
``LCINV_PROGRESS`` is set, which `batch_shapes.py` and `run_target.py` do for the steps they
start; a direct run of a script therefore looks exactly as before.

`Monitor` follows a step's log file while the step runs. It reads the `emit` markers and the
progress line of dynesty (``ncall``, ``dlogz``) and renders one status line:

    [45] step 2/9 global  0:12:31  nested sampling ~[######----] 12,345 calls, dlogz 3.5 -> 0.5

On a terminal the line is redrawn in place; otherwise (log files, ``nohup``, several targets in
parallel) a line is printed whenever the stage changes and every `interval` seconds.
"""
import json
import math
import os
import re
import shutil
import sys
import threading
import time

ENV = "LCINV_PROGRESS"
PREFIX = "@@lcinv-progress "

_NCALL = re.compile(r"ncall:\s*(\d+)")
_DLOGZ = re.compile(r"dlogz:\s*([0-9.]+|inf)\s*>\s*([0-9.]+)")


def enabled():
    """True if the parent process asked for progress markers."""
    return bool(os.environ.get(ENV))


def emit(stage, done=None, total=None, note=""):
    """Report a milestone (no-op unless ``LCINV_PROGRESS`` is set).

    Parameters
    ----------
    stage : str
        What runs now, e.g. ``'geometry'``, ``'nested sampling'``, ``'S2 NUTS'``.
    done, total : int, optional
        Position within the stage (e.g. station 37 of 212).
    note : str, optional
        Short detail shown after the stage.
    """
    if not enabled():
        return
    rec = dict(stage=str(stage), done=done, total=total, note=str(note))
    sys.stdout.write(PREFIX + json.dumps(rec) + "\n")
    sys.stdout.flush()


def bar(frac, width=10):
    """Text progress bar ``[####------]`` for a fraction in [0, 1]."""
    frac = min(max(float(frac), 0.0), 1.0)
    n = int(round(frac * width))
    return "[" + "#" * n + "-" * (width - n) + "]"


def fmt_time(seconds):
    """``h:mm:ss``."""
    s = int(max(seconds, 0))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


class State:
    """What a step is doing, from its log: the last marker and the last dynesty status."""

    def __init__(self):
        self.stage, self.done, self.total, self.note = "", None, None, ""
        self.ncall, self.dlogz, self.dlogz_target, self.dlogz0 = None, None, None, None

    def feed(self, text):
        """Update from new log text; returns True if anything changed."""
        changed = False
        for chunk in re.split(r"[\r\n]", text):
            if not chunk:
                continue
            if chunk.startswith(PREFIX):
                try:
                    rec = json.loads(chunk[len(PREFIX):])
                except ValueError:
                    continue
                if rec.get("stage") != self.stage:
                    self.ncall = self.dlogz = self.dlogz_target = self.dlogz0 = None
                self.stage, self.done, self.total = rec.get("stage", ""), rec.get("done"), rec.get("total")
                self.note = rec.get("note", "")
                changed = True
                continue
            m = _NCALL.search(chunk)
            d = _DLOGZ.search(chunk)
            if m:
                self.ncall = int(m.group(1))
                changed = True
            if d:
                v = float(d.group(1))
                if math.isfinite(v):
                    self.dlogz = v
                    self.dlogz_target = float(d.group(2))
                    if self.dlogz0 is None or v > self.dlogz0:
                        self.dlogz0 = v
                    changed = True
        return changed

    def nested_fraction(self):
        """Rough completion of nested sampling: how far ln(dlogz) has come from its largest value
        towards the stopping value. dlogz falls roughly exponentially late in a run, so this is an
        indication, not a time estimate."""
        if self.dlogz is None or not self.dlogz_target or not self.dlogz0:
            return None
        a, b, c = math.log(max(self.dlogz0, 1e-12)), math.log(max(self.dlogz, 1e-12)), math.log(self.dlogz_target)
        if a <= c:
            return 1.0
        return min(max((a - b) / (a - c), 0.0), 1.0)

    def describe(self):
        """One-line description of the current activity; the most useful part first, so that a
        line cut at the terminal width keeps it."""
        parts = [self.stage] if self.stage else []
        if self.done is not None and self.total:
            parts.append(f"{bar(self.done / self.total)} {self.done}/{self.total}")
        if self.ncall is not None or self.dlogz is not None:
            f = self.nested_fraction()
            s = ("~" + bar(f) + " ") if f is not None else ""
            if self.ncall is not None:
                s += f"{self.ncall:,} calls"
            if self.dlogz is not None:
                s += f", dlogz {self.dlogz:.3g} -> {self.dlogz_target:g}"
            parts.append(s.strip(", "))
        if self.note:
            parts.append(f"({self.note})")
        return "  ".join(parts)


class Reporter:
    """Where status lines go: redrawn in place on a terminal, else printed as lines."""

    _lock = threading.Lock()

    def __init__(self, mode="auto", interval=300.0, stream=None):
        self.stream = stream or sys.stdout
        if mode == "auto":
            mode = "live" if getattr(self.stream, "isatty", lambda: False)() else "lines"
        self.mode = mode            # 'live', 'lines' or 'quiet'
        self.interval = float(interval)
        self._last_line, self._last_time, self._width = "", 0.0, 0

    def message(self, text):
        """A permanent line (step started, step finished)."""
        if self.mode == "quiet":
            return
        with self._lock:
            self._clear()
            self.stream.write(text + "\n")
            self.stream.flush()

    def status(self, text, key=None):
        """A transient status. `key` identifies the stage: in line mode a new key prints at once,
        the same key at most every `interval` seconds."""
        if self.mode == "quiet":
            return
        now = time.time()
        with self._lock:
            if self.mode == "live":
                cols = shutil.get_terminal_size((100, 20)).columns
                line = text[:cols - 1]
                self.stream.write("\r" + line + " " * max(self._width - len(line), 0))
                self.stream.flush()
                self._width = len(line)
            else:
                if key != self._last_line or now - self._last_time >= self.interval:
                    self.stream.write(text + "\n")
                    self.stream.flush()
                    self._last_line, self._last_time = key, now

    def _clear(self):
        if self.mode == "live" and self._width:
            self.stream.write("\r" + " " * self._width + "\r")
            self._width = 0

    def done(self):
        """End a live line."""
        with self._lock:
            self._clear()
            self.stream.flush()


class Monitor:
    """Follow a log file from byte `start` and report the step's progress until `stop`.

    Parameters
    ----------
    log : str
        Log file the step writes to.
    prefix : str
        Shown before every status, e.g. ``'[45] step 2/9 global'``.
    reporter : Reporter
    start : int
        Byte offset where this step's output begins.
    poll : float
        Seconds between reads.
    """

    def __init__(self, log, prefix, reporter, start=0, poll=1.0):
        self.log, self.prefix, self.rep, self.pos, self.poll = log, prefix, reporter, start, poll
        self.state = State()
        self.t0 = time.time()
        self._stop = threading.Event()
        self._thread = None

    def read(self):
        """Read new log text and update the state."""
        try:
            with open(self.log, "rb") as f:
                f.seek(self.pos)
                data = f.read()
                self.pos = f.tell()
        except OSError:
            return False
        if not data:
            return False
        return self.state.feed(data.decode("utf-8", errors="replace"))

    def line(self):
        """The status line now."""
        what = self.state.describe() or "starting"
        return f"{self.prefix}  {fmt_time(time.time() - self.t0)}  {what}"

    def _loop(self):
        while not self._stop.is_set():
            self.read()
            if self.rep.mode == "live" or self.state.describe():
                self.rep.status(self.line(), key=self.state.stage)
            self._stop.wait(self.poll)

    def __enter__(self):
        if self.rep.mode != "quiet":
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.rep.done()
        return False
