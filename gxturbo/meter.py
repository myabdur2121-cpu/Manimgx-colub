"""gxturbo.meter — itemized bill for a render run (Ward H debt paid).

User's law (sprint-2 post-mortem): unexplained seconds are the offense.
Every run must end with a line that accounts for ALL wall time:

    COST[label] build 40.1s | physics 0.0s | frame-loop 12.3s (240 fr, 51 ms avg)
                | startup+encode+misc 18.0s | TOTAL 70.4s

Usage:
    meter = CostMeter()
    with meter.phase("build"):   ... construct scene ...
    with meter.phase("physics"): ... inside a heavy updater ...   # optional
    meter.frame_tick()           # call once per frame (e.g. from a World system)
    meter.report("bench B=64")   # prints + returns the line

Note: in GX the encoder is fed per frame, so the frame-loop bucket is
python+draw+per-frame-encode together; the remainder bucket is startup,
file close, and anything unmetered.  Finer split = future work, but no
second is outside the bill.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

__all__ = ["CostMeter"]


class CostMeter:
    def __init__(self):
        self._t0 = time.time()
        self.phases: dict[str, float] = {}
        self.frames = 0
        self.frame_s = 0.0
        self._last = None

    @contextmanager
    def phase(self, name):
        t = time.time()
        try:
            yield
        finally:
            self.phases[name] = self.phases.get(name, 0.0) + time.time() - t

    def frame_tick(self):
        """Call once per frame; accumulates the frame-loop bucket."""
        now = time.time()
        if self._last is not None:
            self.frame_s += now - self._last
            self.frames += 1
        self._last = now

    def report(self, label=""):
        total = time.time() - self._t0
        rest = total - sum(self.phases.values()) - self.frame_s
        parts = [f"{k} {v:.1f}s" for k, v in self.phases.items()]
        if self.frames:
            parts.append(f"frame-loop {self.frame_s:.1f}s ({self.frames} fr, "
                         f"{1e3 * self.frame_s / self.frames:.1f} ms avg)")
        parts.append(f"startup+encode+misc {rest:.1f}s")
        line = f"COST[{label}] " + " | ".join(parts) + f" | TOTAL {total:.1f}s"
        print(line, flush=True)
        return line
