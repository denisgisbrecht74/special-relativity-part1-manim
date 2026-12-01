"""Sound effects of physical events: a flash leaving
the lamp, light reaching a wall (and leaving its mark), a light clock's
mirror, a ball bouncing, two balls sticking, the rope snapping. Rather
sparse: nothing on equations, labels, knob turns or camera moves. A sound
marks an event in the picture on screen, never a sound wave in the world.

Each scene logs its events while it renders (a dry run is enough: every
frame is still stepped) to media/sfx/<Scene>.json, in scene time; from these
the video's effects stem was laid out on the narration's clock. The sounds
themselves are not part of this repository; the log is harmless without them.

    sfx.hit("flash", pan=-0.3)            # now
    sfx.Watch(scene, clock, events)       # whenever a clock passes an event

`Cues` starts a scene's log, so scenes without sounds write an empty one.
"""

import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "media" / "sfx"
_log = None


def begin(scene, t0):
    global _log
    _log = dict(scene=scene, name=type(scene).__name__, t0=t0, events=[])
    _write()


def _write():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{_log['name']}.json").write_text(json.dumps(
        dict(t0=_log["t0"], events=_log["events"])))


def hit(kind, t=None, pan=0.0, gain=1.0):
    """A sound of `kind` at scene time t (default: now); pan from -1 (left)
    to 1 (right), where the event is on screen."""
    if _log is None:
        return
    if t is None:
        t = _log["scene"].renderer.time
    _log["events"].append([round(t, 4), kind, round(max(-1.0, min(1.0, pan)), 3),
                           round(gain, 3)])
    _write()


def pan_of(k, p):
    """Pan for a world point p seen by camera k: its screen x over the
    frame's half width."""
    return k(p)[0] / 7.1


class Watch:
    """Sounds whenever `clock()` passes an event: each frame, every
    (level, kind, pan) of `events(lo, hi)` with lo < level <= hi sounds at
    the moment the clock got there (interpolated within the frame). Only a
    clock running forward makes sounds: a rewind, a jump (set_value) or a
    knob turn that moves the events past a still clock does not. `on()`
    says whether the picture is shown. A clock that also moves with the
    knob (a clock's own time at the observer's now) names the observer's
    time as `moving`: it sounds only while that time runs forward."""

    def __init__(self, scene, clock, events, on=lambda: True, max_rate=40.0, moving=None):
        self.scene, self.clock, self.events, self.on = scene, clock, events, on
        self.max_rate, self.moving = max_rate, moving
        self.prev = self.prev_m = None
        scene.add_updater(self._step)

    def _step(self, dt):
        c = self.clock()
        p, self.prev = self.prev, c
        if self.moving is not None:
            m = self.moving()
            pm, self.prev_m = self.prev_m, m
            if pm is None or not m > pm:
                return
        if p is None or c is None or not c > p:
            return
        if c - p > self.max_rate * max(dt, 1 / 15):
            return                                 # a jump, not time passing
        if not self.on():
            return
        now = self.scene.renderer.time
        for level, kind, pan, *g in self.events(p, c):
            if p < level <= c:
                f = (level - p) / (c - p)
                hit(kind, now - dt + f * dt, pan, g[0] if g else 1.0)


def every(step, kind, pan=lambda: 0.0, gain=1.0, start=-math.inf):
    """events() for a sound at every multiple of `step` (from `start` on)."""
    def ev(lo, hi):
        n0, n1 = math.floor(lo / step) + 1, math.floor(hi / step)
        return [(n * step, kind, pan(), gain) for n in range(n0, n1 + 1) if n * step >= start]
    return ev
