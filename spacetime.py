"""Events and worldlines for the diagram and its "now" slice (no Manim here).

Everything is stored once, in the track's coordinates (c = 1 inside this
module: times are c t). An observer moving at u along the track sees the
same events through `boost`; a straight worldline stays straight. The stage
strip under the diagram is that observer's picture at one of its moments:
each worldline cut by the observer's same-moment line (`at`).

So the diagram, the slice and the strip cannot disagree: all three are
drawn from these worldlines.
"""

from __future__ import annotations

import math


def gamma(u):
    return 1.0 / math.sqrt(1.0 - u * u)


def boost(t, x, u):
    """An event (c t, x) of the track's, in the coordinates of an observer
    moving at u (in units of c) along the track."""
    g = gamma(u)
    return g * (t - u * x), g * (x - u * t)


def rel(w, u):
    """The speed of something moving at w on the track, for observer u."""
    return (w - u) / (1.0 - w * u)


class Line:
    """A worldline x = x0 + w t on the track, from track time t0 to t1."""

    def __init__(self, x0, w, t0=-math.inf, t1=math.inf):
        self.x0, self.w, self.t0, self.t1 = x0, w, t0, t1

    def at_track(self, t):
        return self.x0 + self.w * t

    def at(self, tp, u):
        """Where observer u finds it at its time tp, or None if the line
        does not exist then. Solves tp = gamma (t - u x(t)) for t."""
        t = (tp / gamma(u) + u * self.x0) / (1.0 - u * self.w)
        if not self.t0 - 1e-9 <= t <= self.t1 + 1e-9:
            return None
        x = self.at_track(t)
        return boost(t, x, u)[1]

    def ends(self, u, lo=-50.0, hi=50.0):
        """The segment in observer u's coordinates, clipped to track times
        [max(t0, lo), min(t1, hi)]: two points (c t', x')."""
        ta, tb = max(self.t0, lo), min(self.t1, hi)
        a = boost(ta, self.at_track(ta), u)
        b = boost(tb, self.at_track(tb), u)
        return a, b


class Flash:
    """Section 1's flash in the track's coordinates: the lamp in the middle
    of a train of length L (as the track measures it) moving at v, flashing
    at the origin. Everything the diagram and the strip need."""

    def __init__(self, L, v):
        self.L, self.v = L, v
        h = L / 2
        self.tr = h / (1 + v)                 # rear arrival (c t)
        self.tf = h / (1 - v)                 # front arrival
        self.rear_event = (self.tr, -self.tr)
        self.front_event = (self.tf, self.tf)
        self.rear = Line(-h, v)
        self.front = Line(h, v)
        self.lamp = Line(0.0, v)
        self.light_back = Line(0.0, -1.0, 0.0, self.tr)
        self.light_fwd = Line(0.0, 1.0, 0.0, self.tf)
        self.mark_rear = Line(-self.tr, 0.0, self.tr)     # marks stand on the track
        self.mark_front = Line(self.tf, 0.0, self.tf)

    def event_time(self, ev, u):
        return boost(ev[0], ev[1], u)[0]
