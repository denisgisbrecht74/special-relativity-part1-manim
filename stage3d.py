"""The train stage in 2.5D, as one live world a scene plays with.

`World` holds the state (where the train is, the flash, the camera, whose
picture we are in) in trackers and draws the whole stage every frame
through `world.Cam`. A scene changes the state with the methods below, so
the stage is one continuous shot: section 1 and the hook are this world
from the first frame to the last, and the scene seams are just its state.

Whose picture: the camera carries the observer. In the
track's picture it stands with the blue figure on the platform; in the
train's it rides with the passenger (`gain` = 1). A change of observer is
`switch`: the world is stopped first (and usually rewound before the events
in question), then the camera moves in a low arc to the other figure.

Two clocks run here, and they are kept apart on purpose:
  - the cruise: the train's speed on the ground `spd` (screen units per
    second), integrated each frame; used while nothing relativistic is on;
  - the flash: `A`, the time since the flash, advanced at `arate`. In the
    track's picture the train is locked to it (X = fx + vf A), so the walls
    and the light always agree; in the train's picture the light runs from
    the train's own middle at C.
Light runs C = 1.6 screen units per second. Section 1 draws the train at
L = 6 in both pictures (the assumption nobody questions until section 2).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from manim import (VGroup, ValueTracker, always_redraw, smooth, there_and_back,
                   MathTex, UP, RIGHT)

import sfx
import world as w
from theme import ACCENT, FG, SECOND, THIRD

C = 1.6
OBS_Z = 3.0
OBS_D = 7.5          # the track's observers stand in line, six sleepers apart (periodic)
BADGE_XY = (-6.55, 3.25, 0.0)       # the observer marker, top left; readouts sit to its right
READOUT_SHIFT = 0.8
STATE = Path(__file__).resolve().parent / "states"
KEYS = ("L", "X", "A", "arate", "spd", "gain", "camg", "dist", "elev", "yaw", "cy", "ty", "tz", "camo", "flen", "window", "zoom", "badge_on", "spacing", "plat_on",
        "here_tr", "here_tn", "me_tr", "me_tn", "inner", "walls", "who", "fig_tn", "fig_tr", "lamp_on", "toss", "toss_rate", "obs_alpha", "track_glow", "mark_mix", "train_on", "sphere", "fmark")


def save_state(name, world):
    """The world's state at the end of a scene, for the next scene to open
    on (scene seams: the last frame of one is the first of the next). The
    states of the final 30 fps render are in states/, so every scene opens
    as in the video, in any order; SAVE_STATE=1 writes new ones."""
    import os
    if not os.environ.get("SAVE_STATE"):
        return
    STATE.mkdir(parents=True, exist_ok=True)
    d = {k: getattr(world, k).get_value() for k in KEYS}
    d.update(flash=world.flash, marks=world.marks, obs=world.obs,
             mark_target=str(world.mark_target), ground0=world.ground0,
             badge_xy=list(map(float, world.badge_xy)), lit_fixed=world.lit_fixed,
             tr_ball=world.tr_ball, out=getattr(world, "_out", None))
    (STATE / f"{name}.json").write_text(json.dumps(d))


def load_state(name, world):
    d = json.loads((STATE / f"{name}.json").read_text())
    for k in KEYS:
        if k in d:
            getattr(world, k).set_value(d[k])
    world.flash, world.obs = d["flash"], d["obs"]
    world.marks = [tuple(m) for m in d["marks"]]
    world.mark_target = d.get("mark_target", FG)
    world.ground0 = d.get("ground0", 0.0)
    world.badge_xy = np.array(d.get("badge_xy", BADGE_XY))
    world.lit_fixed = d.get("lit_fixed")
    world.tr_ball = d.get("tr_ball")
    if d.get("out"):
        world._out = d["out"]


def _fade(m, a):
    # every stop of a gradient scaled (the rails, drawn as
    # one gradient line each, took their faded first stop as the whole line's
    # opacity and stayed invisible while a picture faded in)
    for sm in m.family_members_with_points():
        sm.set_fill(opacity=sm.get_fill_opacity() * a, family=False)
        ops = sm.get_stroke_opacities()
        if len(ops) > 1:
            sm.set_stroke(opacity=[float(o) * a for o in ops], family=False)
        else:
            sm.set_stroke(opacity=sm.get_stroke_opacity() * a, family=False)
    return m


class World:
    SPHERE_ONLY = True      # the flash drawn as its sphere only, everywhere: no separate signals

    def __init__(self, scene, L=6.0, x=-9.0, cam_x=0.0, riding=False, spd=0.9,
                 obs=(0.0,), elev=19.0, dist=12.5, yaw=0.0, cy=-0.5, ty=-1.0, zoom=1.0,
                 lamp=False, t0=0.0):
        self.scene = scene
        self.L = ValueTracker(L)
        self.X = ValueTracker(x)               # the train's middle (the lamp), on the ground
        self.A = ValueTracker(-1.0)            # time since the flash
        self.arate = ValueTracker(0.0)
        self.spd = ValueTracker(spd)
        self.gain = ValueTracker(1.0 if riding else 0.0)
        self.camg = ValueTracker(x if riding else cam_x)
        self.dist = ValueTracker(dist)
        self.elev = ValueTracker(elev)
        self.yaw = ValueTracker(yaw)
        self.lift = ValueTracker(0.0)
        self.cy = ValueTracker(cy)
        self.zoom = ValueTracker(zoom)
        self.ty = ValueTracker(ty)
        self.tz = ValueTracker(0.6)
        self.camo = ValueTracker(0.0)          # an extra offset of the camera along x
        self.flen = ValueTracker(0.0)          # > 0: the focal length, fixed while dist changes
        self.window = ValueTracker(0.0)        # the near wall made solid around a window (inside)
        self.win = (1.35, 0.62, 1.62)          # the window: half its length, bottom, top (above the floor)
        self.ground0 = 0.0                     # a sleeper sits here (ground x)
        self.spacing = ValueTracker(w.SLEEPER) # the sleepers' spacing in this picture
        self.plat_on = ValueTracker(1.0)       # the platform and its people (section 2 hides them)
        self.lit_fixed = None                  # (rear, front) wall light, when no flash runs
        # the corner marker: whose picture this is (blue: the track's,
        # coral: the train's), crossfading with `who`
        self.badge_on = ValueTracker(1.0)
        self.badge_xy = np.array(BADGE_XY)
        # whose picture we are in: we take that observer's place, so their
        # figure is not shown; the other one appears only when the voice
        # speaks of them, and both when the two pictures are compared
        self.who = ValueTracker(1.0 if riding else 0.0)     # 0: the track, 1: the train
        self.fig_tn = ValueTracker(0.0)        # the passenger, shown (0..1)
        self.fig_tr = ValueTracker(0.0)        # the track's observer(s) on the platform, shown
        self.here_tr = ValueTracker(0.0)       # a pulse of the observer's colour at their feet
        self.here_tn = ValueTracker(0.0)
        # "you are here" (the two observers must be told
        # apart at a glance): a steady pool at the feet of the observer whose
        # picture we are in. The camera stands with that track observer (or
        # rides with the passenger), so they stay put on screen while
        # everything else moves; the pool slides over to the next observer
        # in line when the camera moves on (`hop`)
        self.me_tr = ValueTracker(0.0)
        self.me_tn = ValueTracker(0.0)
        self.inner = ValueTracker(0.0)         # inside, facing the far wall: walls drawn solid
        self.walls = ValueTracker(1.0)         # the train's walls and roof (0: a flatcar)
        self.tr_ball = None                    # a ball the track observer bounces: dict(x, t)
        self.lamp_on = ValueTracker(1.0 if lamp else 0.0)
        self.fmark = ValueTracker(0.0)         # where the lamp flashed, marked on the track (track's picture; section 2)
        self.sphere = ValueTracker(0.0)        # the flash's light drawn as its sphere, cut to the car (w.car_sphere)
        self.train_on = ValueTracker(1.0)      # the train itself (its lamp and light stay): a lamp on its own
        self.toss = ValueTracker(-1.0)         # the ball's toss clock (< 0: no ball)
        self.toss_rate = ValueTracker(0.0)
        self.ball_at = (-1.7 + 0.32, 0.35)     # the ball, from the train's middle: (x, z)
        self.toss_h = 1.0
        self.toss_y0 = 0.62                    # where the toss starts, above the floor
        self.toss_p = 1.5                      # its period (s)
        self.obs = list(obs)                   # where the track's observer stands, when shown
        self.track_glow = ValueTracker(0.0)
        self.chase = None                      # (camera x it leaves, tracker 0..1, offset)
        self.A_stop = None                     # the flash's clock slows to a stop here
        self.stop_ground = False               # ... and, in the train's picture, the ground too
        self.floor_y = -3.1                    # the platform is not drawn below this (a pane)
        self.mark_mix = ValueTracker(0.0)      # marks: white -> this observer's colour
        self.mark_glow = ValueTracker(0.0)     # a pulse on the marks
        self.mark_target = FG
        self.obs_alpha = ValueTracker(1.0)     # the platform's people, dimmed while measuring
        # the camera stands still: a drift with no reason reads as
        # unsteadiness. Rejected: a breathing drift to keep held pictures alive
        self.breathe = 0.0
        self.breathe_z = 1.0                   # 0: the drift only (a strip lined up with a diagram)
        self.alpha = ValueTracker(1.0)         # the whole picture (a pane fading away)
        self.t0 = t0                           # the scene's start on the narration's clock
        self.flash = None                      # dict(mode, fx, vf) while a flash is on
        self.marks_on = False
        self.mark_gate = None                  # {-1|1: ValueTracker 0..1}: a mark made on cue (stamped as it goes 0 -> 1)
        self.marks = []                        # settled marks: (x on the ground, colour)
        self.under = []                        # extra drawing on the track bed: f(cam) -> VGroup
        self.over = []                         # extra drawing in front of everything
        # a name over an observer the first time they are named
        # ("You", "Me"): tag_tn over the passenger, tag_tr over the track
        # observer standing at tag_x
        self.tag_tn = ValueTracker(0.0)
        self.tag_tr = ValueTracker(0.0)
        self.tag_x = 0.0
        self._tags = (MathTex(r"\text{You}", color=ACCENT).scale(0.8),
                      MathTex(r"\text{Me}", color=SECOND).scale(0.8))
        # the train's speed as an arrow, while it cannot be shown
        # moving; its length in world units per unit of v/c
        self.v_on = ValueTracker(0.0)
        self.v_len = ValueTracker(0.0)
        self.tv_on = ValueTracker(0.0)         # the track's, in the train's picture
        self.track_reveal = ValueTracker(1.0)  # the track drawn out from the middle (0..1)
        self.balls_on = ValueTracker(1.0)      # the balls (the toss and the track's), faded together
        # in the track's picture: move on to the next observer by itself once
        # half the train has left the frame, so a hop
        # can run under anything else the scene does. None: off
        self.autohop = None
        self._hop = None
        if riding:
            self.camg.set_value(x)
        scene.add_updater(self._step)
        # always_redraw, slow as it is (~2 s a frame at ~1500 pieces): a
        # swap of the submobjects instead froze the picture within every play,
        # since Cairo fixes the family it draws at the play's start
        self.mob = always_redraw(self.picture)
        scene.add(self.mob)
        # sounds (sfx.py): the flash leaving the lamp and its light at each
        # wall, on the flash's clock; each ball touching down
        sfx.Watch(scene, lambda: self.A.get_value() if self.flash is not None else None,
                  self._flash_sounds, on=self._heard)
        sfx.Watch(scene, lambda: self.toss.get_value() if self.toss.get_value() >= 0 else None,
                  lambda lo, hi: sfx.every(self.toss_p, "bounce", lambda: sfx.pan_of(
                      self.cam(), (self.X.get_value() + self.ball_at[0], w.Y_FLOOR, 0.0)),
                      gain=0.7)(lo, hi), on=self._heard)
        sfx.Watch(scene, lambda: self.tr_ball["t"] if self.tr_ball is not None else None,
                  lambda lo, hi: sfx.every(self.toss_p, "bounce", lambda: sfx.pan_of(
                      self.cam(), (self._ball_x(), w.Y_PLAT, OBS_Z)), gain=0.7)(lo, hi),
                  on=self._heard)

    def _ball_x(self):
        """Where the track's ball we hear is: its own, or (every observer
        bouncing one) the one of the observer nearest the camera."""
        if not self.tr_ball.get("all"):
            return self.tr_ball["x"]
        c = self.camg.get_value()
        return min(self.obs, key=lambda o: abs(o - c)) + self.tr_ball.get("dx", 0.0) if self.obs else c

    # --- time -------------------------------------------------------------
    def _step(self, dt):
        x_before = self.X.get_value()
        rate = self.arate.get_value()
        slow = 1.0
        if self.A_stop is not None and rate > 0:
            # slow to a stop at A_stop (a freeze would read as a jump); in
            # the train's picture the sliding ground slows with it
            left = self.A_stop - self.A.get_value()
            slow = float(np.clip(left / 0.6, 0.0, 1.0)) ** 0.7
            if left < 1e-3:
                slow = 0.0
                self.arate.set_value(0.0)
                if self.flash is not None and self.flash["mode"] == "train" and self.stop_ground:
                    self.spd.set_value(0.0)
        self.A.increment_value(rate * slow * dt)
        if self.flash is not None and (self.flash["mode"] == "track" or self.flash.get("lock")):
            self.X.set_value(self.flash["fx"] + self.flash["vf"] * self.A.get_value())
        else:
            g = slow if (self.flash is not None and self.stop_ground) else 1.0
            self.X.increment_value(self.spd.get_value() * g * dt)
        self.camg.increment_value(self.gain.get_value() * (self.X.get_value() - x_before))
        if self.autohop is not None:
            if self._hop is not None:
                t, c0 = self._hop
                t += dt
                dur = self.autohop.get("dur", 1.2)
                self.camg.set_value(c0 + OBS_D * smooth(min(1.0, t / dur)))
                self._hop = None if t >= dur else (t, c0)
            else:
                if self.autohop.get("sym"):
                    # symmetric: the hop starts with the
                    # train as far right of the middle as it ends up left of
                    # it (the hop is one spacing, the train moves on meanwhile)
                    dur = self.autohop.get("dur", 1.2)
                    thr = max(0.5, 0.5 * (OBS_D - abs(self.spd.get_value()) * dur))
                else:
                    k = self.cam()
                    thr = self.autohop.get("at", 1.0) * 7.11 / k.scale((self.camg.get_value(), w.Y_MID, 0.0))
                if self.X.get_value() - self.camg.get_value() > thr and not self.autohop.get("hold"):
                    self._hop = (0.0, self.camg.get_value())
        if self.chase is not None:
            c0, a, off = self.chase
            f = a.get_value()
            self.camg.set_value((1 - f) * c0 + f * (self.X.get_value() + off))
        self.toss.increment_value(self.toss_rate.get_value() * dt)
        if self.tr_ball is not None:
            self.tr_ball["t"] += dt
        f = self.flash
        if f is not None and f["mode"] == "train":
            # the train's picture: where on the (sliding) ground each arrival
            # happens, for its mark; forgotten again when rewound
            hits = f.setdefault("hits", {})
            tr, tf = self.arrivals()
            h = self.L.get_value() / 2
            for sgn, t in (("-1", tr), ("1", tf)):
                if self.A.get_value() >= t and sgn not in hits:
                    xa = f["fx"] + f["vf"] * t if f.get("lock") else self.X.get_value()
                    hits[sgn] = xa + int(sgn) * h
                elif self.A.get_value() < t:
                    hits.pop(sgn, None)

    def cam(self):
        a = self.lift.get_value()
        # the camera breathes: a slow drift so a held picture never stands
        # dead still. Both panes breathe alike (scene time), so
        # pictures lined up on screen stay lined up.
        t = self.t0 + self.scene.renderer.time       # narration time: seams match
        b = self.breathe
        dx = b * 0.16 * math.sin(2 * math.pi * t / 11.0) * min(1.0, 1.25 / self._zoom())
        dz = 1.0 + b * self.breathe_z * 0.018 * math.sin(2 * math.pi * t / 13.0 + 1.0)
        return w.Cam((self.camg.get_value() + self.camo.get_value() + dx, self.ty.get_value(),
                      self.tz.get_value()),
                     dist=self.dist.get_value() + 1.6 * a, yaw=math.radians(self.yaw.get_value()),
                     elev=math.radians(self.elev.get_value() + 6.0 * a),
                     zoom=self._zoom() * dz, centre=(0.0, self.cy.get_value()))

    def _zoom(self):
        f = self.flen.get_value()
        return f / self.dist.get_value() if f > 0 else self.zoom.get_value()

    # --- the flash ----------------------------------------------------------
    def start_locked_train_flash(self, v, pre, marks=True):
        """The train's picture with the ground's sliding tied to the flash's
        clock (X = fx + v A), so where the marks land on the track is known
        beforehand. `pre`: seconds of flash time before the flash."""
        self.flash = dict(mode="train", fx=self.X.get_value() + v * pre, vf=v, lock=True)
        self.marks_on = marks
        self.A.set_value(-pre)

    def arrivals(self):
        """(rear, front) arrival times after the flash, in this picture."""
        h = self.L.get_value() / 2
        f = self.flash
        if f is None:
            return math.inf, math.inf
        if f["mode"] == "train":
            return h / C, h / C
        return h / (C + f["vf"]), h / (C - f["vf"])

    def arrival_x(self, which):
        """Where on the ground an arrival happens (track's picture)."""
        f = self.flash
        tr, tf = self.arrivals()
        t = tr if which < 0 else tf
        h = self.L.get_value() / 2
        if f["mode"] == "track":
            return f["fx"] + f["vf"] * t + which * h
        return None

    def _heard(self):
        return self.alpha.get_value() * self.vis() > 0.3

    def _flash_sounds(self, lo, hi):
        """The flash's sounds on its clock A: the lamp at 0, each wall's
        arrival (only with the walls on)."""
        f, k = self.flash, self.cam()
        h = self.L.get_value() / 2

        def pan(t, sgn):
            if f["mode"] == "track" or f.get("lock"):
                x = f["fx"] + f["vf"] * t
            else:
                x = self.X.get_value()
            return sfx.pan_of(k, (x + sgn * h, w.Y_MID, 0.0))
        out = [(0.0, "flash", pan(0.0, 0))]
        if self.walls.get_value() > 0.5:
            tr, tf = self.arrivals()
            out += [(tr, "hit", pan(tr, -1)), (tf, "hit", pan(tf, 1))]
        return out

    def live(self):
        return self.flash is not None and self.A.get_value() > 0

    def wall_lit(self, which):
        if self.lit_fixed is not None:
            return self.lit_fixed[0 if which < 0 else 1]
        if not self.live():
            return 0.0
        s = self.A.get_value() - self.arrivals()[0 if which < 0 else 1]
        return 0.0 if s < 0 else 0.45 + 0.55 * math.exp(-s / 0.5)

    def _light(self, k):
        out = VGroup()
        fm = self.fmark.get_value()
        if fm > 0.01 and self.flash is not None and self.flash["mode"] == "track" and self.A.get_value() >= 0:
            out.add(w.flash_mark(k, self.flash["fx"], fm, age=self.A.get_value()))
        if not self.live():
            return out
        a = self.A.get_value()
        tr, tf = self.arrivals()
        base = self.X.get_value() if self.flash["mode"] == "train" else self.flash["fx"]
        if self.flash["mode"] == "train":
            # the train may have moved on the ground since: the light runs
            # from the train's middle, so it is drawn relative to it
            base = self.X.get_value()
        xr, xf = base - C * min(a, tr), base + C * min(a, tf)
        sp = self.sphere.get_value()
        if self.SPHERE_ONLY:
            # the sphere alone: its two ends are the light that reaches the
            # walls
            sp = 1.0
        if sp > 0.01:
            # the sphere around the point the light left: the lamp in the
            # train's picture, the spot where it flashed in the track's
            h = self.L.get_value() / 2
            x = self.X.get_value()
            out.add(w.car_sphere(k, base, C * a, x - h, x + h, opacity=sp))
        if self.SPHERE_ONLY:
            return out
        if a < tr:
            out.add(w.photon(k, xr, -1, clip=(xr, base)))
        if a < tf:
            out.add(w.photon(k, xf, +1, clip=(base, xf)))
        return out

    def _lamp_glow(self):
        if self.flash is None or self.A.get_value() < 0:
            return 0.0
        return math.exp(-self.A.get_value() / 0.35)

    def _event_marks(self, k):
        out = VGroup()
        if not (self.marks_on and self.live()):
            return out
        tr, tf = self.arrivals()
        h = self.L.get_value() / 2
        made = []
        for t, sgn in ((tr, -1), (tf, +1)):
            if self.A.get_value() >= t:
                if self.flash["mode"] == "track":
                    x = self.flash["fx"] + self.flash["vf"] * t + sgn * h
                else:
                    x = self.flash.get("hits", {}).get(str(sgn))
                    if x is None:
                        continue
                # a train of no length: both arrivals are one event, and
                # leave one mark (not two on one spot)
                if any(abs(x - m) < 0.1 for m in made):
                    continue
                made.append(x)
                gate = self.mark_gate.get(sgn) if self.mark_gate else None
                if gate is None:
                    m = w.track_mark(k, x, age=self.A.get_value() - t)
                else:                      # made on its word, not as the light arrives
                    g = gate.get_value()
                    if g < 0.01:
                        continue
                    m = w.track_mark(k, x, age=0.45 * g)
                    m = _fade(m, min(1.0, 4 * g)) if g < 0.25 else m
                out.add(self._tint(m))
        return out

    def _tint(self, m):
        g = self.mark_glow.get_value()
        if g > 0.01:
            foot = m[-1].get_center()
            m.add_to_back(w.glow(foot, self.mark_target if self.mark_mix.get_value() > 0.5
                                 else FG, 0.5, strength=1.3 * g))
        a = self.mark_mix.get_value()
        if a > 0.01:
            from manim import ManimColor, interpolate_color
            m.set_color(interpolate_color(ManimColor(FG), ManimColor(self.mark_target), a))
        return m

    # --- the ball toss (everyday speed: nothing relativistic) ----------------
    def _ball(self, k, x):
        t = self.toss.get_value()
        if t < 0:
            return VGroup()
        bx, bz = self.ball_at
        b = self._bounce(k, (x + bx, w.Y_FLOOR + self.toss_y0, bz), t, self.toss_h)
        a = self.balls_on.get_value()
        return b if a > 0.99 else _fade(b, a)

    def _bounce(self, k, base, t, h):
        """A ball tossed up from `base` (or bouncing on it) every toss_p s."""
        P = self.toss_p
        tau = t % P
        hgt = 4 * h * (tau / P) * (1 - tau / P)
        at = (base[0], base[1] + hgt, base[2])
        if not k.sees(at):
            return VGroup()
        s = k.scale(at)
        from manim import Dot
        return VGroup(w.glow(k(at), THIRD, 0.3 * s, strength=0.6),
                      Dot(k(at), radius=0.12 * s, color=THIRD))

    # --- the picture, far to near -----------------------------------------
    def picture(self):
        k = self.cam()
        cx, x, L = k.t[0], self.X.get_value(), self.L.get_value()
        # inside the train (looking out of its window), everything outside
        # is farther than the train's walls: drawn first
        cp = k.pos
        inside = (abs(cp[0] - x) < L / 2 and w.Y_FLOOR < cp[1] < w.Y_FLOOR + w.CAR_H
                  and abs(cp[2]) < w.W)
        sp = self.spacing.get_value()
        rv = self.track_reveal.get_value()
        far = VGroup()
        if rv > 0.005:
            # drawn out from the frame's middle (screen x 0), not from the
            # camera's target, which rides with the train
            far.add(w.track(k, self.ground0, cx - 18 * rv, cx + 18 * rv, spacing=sp))
        for f in self.under:
            far.add(f(k))
        for xm, col in self.marks:
            m = w.track_mark(k, xm)
            far.add(self._tint(m.set_color(col)) if col != FG else self._tint(m))
        far.add(self._event_marks(k))
        near = VGroup()
        g = self.track_glow.get_value()
        if g > 0.01:
            for z in (-w.RAIL, w.RAIL):
                near.add(w.seg(k, (cx - 18, w.Y_TRACK + 0.06, z), (cx + 18, w.Y_TRACK + 0.06, z),
                               SECOND, 16, 0.25 * g, dim=True))
        po = self.plat_on.get_value()
        if po > 0.01:
            pl = w.platform(k, self.ground0, cx - 18, cx + 18, tile=2 * sp, floor=self.floor_y)
            near.add(_fade(pl, po) if po < 0.99 else pl)
        me = self.me_tr.get_value()
        for o in self.obs:
            a = self.obs_alpha.get_value() * self.fig_tr.get_value() * po
            if abs(o - cx) < 12 and a > 0.01:
                here = self.here_tr.get_value()
                if me > 0.01:
                    here += me * 0.9 * float(np.clip(1.0 - abs(o - cx) / 2.5, 0.0, 1.0))
                p = w.person(k, (o, w.Y_PLAT, OBS_Z), SECOND, h=1.05, here=here, ground=1.0)
                if a < 0.99:
                    for sm in p[1:].family_members_with_points():
                        sm.set_fill(opacity=sm.get_fill_opacity() * a, family=False)
                        sm.set_stroke(opacity=sm.get_stroke_opacity() * a, family=False)
                near.add(p)
        train = self._train(k, x, L)
        ball = self._ball(k, x)
        if self.tr_ball is not None:
            # every track observer in view bounces one, in step
            # (the same world in two pictures); one at "x" otherwise
            xs = [o for o in self.obs if abs(o - cx) < 12] if self.tr_ball.get("all") \
                else [self.tr_ball["x"]]
            dx = self.tr_ball.get("dx", 0.0)
            a = self.obs_alpha.get_value() * self.fig_tr.get_value() * po if self.tr_ball.get("all") else 1.0
            a *= self.balls_on.get_value()
            for xb in xs:
                if a < 0.01:
                    break
                b = self._bounce(k, (xb + dx, w.Y_PLAT + 0.12, OBS_Z + 0.1), self.tr_ball["t"], 1.0)
                near.add(_fade(b, a) if a < 0.99 else b)
        v_on = self.v_on.get_value()
        if v_on > 0.01:
            train.add(w.v_arrow(k, x + L / 2, self.v_len.get_value(), SECOND, opacity=v_on))
        tv_on = self.tv_on.get_value()
        if tv_on > 0.01:
            train.add(w.track_arrow(k, x - L / 2, self.v_len.get_value(), ACCENT, opacity=tv_on))
        tags = VGroup()
        for tr_, mob, foot, h in ((self.tag_tn, self._tags[0], (x - 1.7 * L / 6, w.Y_FLOOR, 0.35), 0.95),
                                  (self.tag_tr, self._tags[1], (self.tag_x, w.Y_PLAT, OBS_Z), 1.05)):
            a = tr_.get_value()
            if a > 0.01 and k.sees(foot):
                if mob is self._tags[0]:
                    # beside the passenger, below the windows: over the head
                    # the window frames ran through it
                    at = (k(foot) + UP * (0.55 * h * k.scale(foot) + 0.1 * (1 - a))
                          + RIGHT * (0.22 * k.scale(foot) + 0.12 + mob.width / 2))
                else:
                    at = k(foot) + UP * (1.22 * h * k.scale(foot) + 0.12 + 0.15 * (1 - a))
                t = mob.copy().move_to(at)
                tags.add(t.set_opacity(a) if a < 0.99 else t)
        out = VGroup(far, near, train, ball) if inside else VGroup(far, train, ball, near)
        for f in self.over:
            out.add(f(k))
        out.add(tags)
        al = self.alpha.get_value()
        vis = al * self.vis()
        if vis < 0.99:
            out = _fade(out, vis)
        # the observer marker fades with the picture, not with vis(): it stays
        # while the picture makes room (section 3's diagram filling the frame)
        b, who = self.badge_on.get_value() * al, self.who.get_value()
        if b > 0.01:
            for col, a in ((SECOND, 1 - who), (ACCENT, who)):
                if a * b > 0.01:
                    out.add(w.person_icon(col, h=0.85, at=self.badge_xy, opacity=a * b))
        return out

    def vis(self):
        """How much of the picture is shown, apart from `alpha` (1 here)."""
        return 1.0

    def _train(self, k, x, L):
        """The train, with its lamp and light. `train_on` fades the train
        but not the lamp or the light: section 1's lamp on its own, whose
        light does not care how the lamp moves (rejected: a separate lamp
        object, which would have needed its own motion and flash clock)."""
        tn = w.Train(k, x, L, walls=self.walls.get_value(), inner=self.inner.get_value())
        on = self.train_on.get_value()
        if on < 0.01:
            out = VGroup()
            if self.lamp_on.get_value() > 0.01:
                lm = w.lamp(k, x, self._lamp_glow())
                out.add(lm.set_opacity(self.lamp_on.get_value()) if self.lamp_on.get_value() < 0.99 else lm)
            out.add(self._light(k))
            return out
        # fading in or out: the same pieces in the same order as the whole
        # train, each faded (the wheels' pop at the fade's end was the frozen
        # draw order, fixed in theme.ZoomScene, not this); the lamp and its
        # light keep their own opacity
        fa = (lambda m: _fade(m, on)) if on < 0.99 else (lambda m: m)
        out = VGroup(fa(tn.back()), fa(tn.end(tn.x0, self.wall_lit(-1))))
        p = w.person(k, (x - 1.7 * L / 6, w.Y_FLOOR, 0.35), ACCENT, h=0.95,
                     here=self.here_tn.get_value() + 0.9 * self.me_tn.get_value())
        room = float(np.clip((L - 0.8) / 1.8, 0.0, 1.0))    # a very short train has no room
        room *= self.fig_tn.get_value() * min(1.0, on)
        if room < 0.99:
            for sm in p.family_members_with_points():
                sm.set_fill(opacity=sm.get_fill_opacity() * room, family=False)
                sm.set_stroke(opacity=sm.get_stroke_opacity() * room, family=False)
        out.add(p)
        if self.lamp_on.get_value() > 0.01:
            lm = VGroup(w.lamp_stand(k, x), w.lamp(k, x, self._lamp_glow()))
            out.add(_fade(lm, self.lamp_on.get_value()) if self.lamp_on.get_value() < 0.99
                    else lm)
        out.add(self._light(k))
        out.add(fa(tn.end(tn.x1, self.wall_lit(+1))), fa(tn.front()))
        wv = self.window.get_value()
        if wv > 0.01:
            hw, yb, yt = self.win
            out.add(fa(w.window_wall(k, tn.x0, tn.x1, x - hw, x + hw, w.Y_FLOOR + yb,
                                     w.Y_FLOOR + yt, opacity=wv)))
        return out

    # --- moves --------------------------------------------------------------
    def ride(self, run_time=3.0):
        """The camera takes up the train's speed (only while nothing
        relativistic is happening: cruising, a ball toss): we are the train."""
        self.scene.play(self.gain.animate.set_value(1.0), self.who.animate.set_value(1.0),
                        run_time=run_time, rate_func=smooth)

    def step_off(self, run_time=2.0):
        """Everyday speeds only: the camera slows down to the ground; we are
        someone standing by the track."""
        self.scene.play(self.gain.animate.set_value(0.0), self.who.animate.set_value(0.0),
                        run_time=run_time, rate_func=smooth)

    def catch_up(self, run_time=2.4, off=0.0, extra=()):
        """Everyday speeds only: the camera catches up with the train and
        rides with it again."""
        a = ValueTracker(0.0)
        self.chase = (self.camg.get_value(), a, off)
        self.scene.play(a.animate.set_value(1.0), self.who.animate.set_value(1.0), *extra,
                        run_time=run_time, rate_func=smooth)
        self.chase = None
        self.gain.set_value(1.0)

    def go_inside(self, run_time=3.4, extra=()):
        """While riding: the camera flies in through the train's side and
        turns round to look out of its window, as the passenger would (we
        are the passenger, so no figure inside). Only for what happens
        inside the train; the experiments need the whole train side-on.

        Three moves: in through the side wall (the focal length eased, not
        the zoom, so the view never balloons), a turn on the spot to face
        the near wall, which becomes solid round a window, and a silent
        re-description of the same camera (target pushed out to the
        platform) so later moves pivot about the right point."""
        sc = self.scene
        self._out = {k: getattr(self, k).get_value()
                     for k in ("ty", "tz", "dist", "yaw", "elev", "zoom", "camo", "cy", "flen")}
        off = self.camg.get_value() - self.X.get_value()
        f_in = 5.1
        f_out = self.zoom.get_value() * self.dist.get_value()
        self.flen.set_value(f_out)
        r = 0.3                                   # the turning radius
        yc = w.Y_FLOOR + 0.95
        # in through the side (first 60 %), turning round as it arrives
        # (from 35 %), so we never stare at the far wall
        din = lambda a: smooth(min(1.0, a / 0.6))
        turn = lambda a: smooth(max(0.0, (a - 0.35) / 0.65))
        sc.play(self.dist.animate(rate_func=din).set_value(r),
                self.flen.animate(rate_func=din).set_value(f_in),
                self.tz.animate(rate_func=din).set_value(0.0),
                self.ty.animate(rate_func=din).set_value(yc),
                self.elev.animate(rate_func=din).set_value(2.0),
                self.cy.animate(rate_func=din).set_value(0.0),
                self.camo.animate(rate_func=din).set_value(-off),
                self.yaw.animate(rate_func=turn).set_value(180.0),
                self.window.animate(rate_func=turn).set_value(1.0),
                *extra, run_time=run_time)

    def go_outside(self, run_time=2.6, extra=()):
        sc = self.scene
        o = self._out
        f_out = o["zoom"] * o["dist"]
        turn = lambda a: smooth(min(1.0, a / 0.6))
        dout = lambda a: smooth(max(0.0, (a - 0.35) / 0.65))
        sc.play(self.yaw.animate(rate_func=turn).set_value(0.0),
                self.window.animate(rate_func=turn).set_value(0.0),
                self.dist.animate(rate_func=dout).set_value(o["dist"]),
                self.flen.animate(rate_func=dout).set_value(f_out),
                self.tz.animate(rate_func=dout).set_value(o["tz"]),
                self.ty.animate(rate_func=dout).set_value(o["ty"]),
                self.elev.animate(rate_func=dout).set_value(o["elev"]),
                self.cy.animate(rate_func=dout).set_value(o["cy"]),
                self.camo.animate(rate_func=dout).set_value(o["camo"]),
                *extra, run_time=run_time)
        self.flen.set_value(0.0)
        self.zoom.set_value(o["zoom"])

    def look_inside(self, run_time=2.6, extra=()):
        """While riding: the camera flies in through the near wall and keeps
        looking ahead, at the far wall, which turns solid (facing away from the track's observer, nothing outside shows, so
        nothing tells us we move). We are the passenger: their figure goes.
        Rejected: turning round to look out of a window (`go_inside`), which
        answers the question the scene is asking before it is asked.

        The focal length is eased, not the zoom, so the view never balloons;
        the far wall fills the frame edge to edge (we see only the wall).
        Level, so what falls inside falls straight down on
        screen (the poured water)."""
        sc = self.scene
        self._out = {k: getattr(self, k).get_value()
                     for k in ("ty", "tz", "dist", "elev", "zoom", "camo", "cy", "flen")}
        off = self.camg.get_value() - self.X.get_value()
        self.flen.set_value(self.zoom.get_value() * self.dist.get_value())
        d_in = 1.3
        late = lambda a: smooth(max(0.0, (a - 0.55) / 0.45))
        sc.play(self.dist.animate.set_value(d_in), self.flen.animate.set_value(2.7 * d_in),
                self.tz.animate.set_value(-w.W), self.ty.animate.set_value(w.Y_FLOOR + 0.85),
                self.elev.animate.set_value(0.0), self.cy.animate.set_value(0.0),
                self.camo.animate.set_value(-off),
                self.inner.animate(rate_func=late).set_value(1.0),
                self.fig_tn.animate.set_value(0.0), self.me_tn.animate.set_value(0.0),
                *extra, run_time=run_time, rate_func=smooth)

    def look_outside(self, run_time=2.2, extra=()):
        """Back out through the near wall to the side view, still riding."""
        o = self._out
        early = lambda a: smooth(min(1.0, a / 0.35))
        self.scene.play(*[getattr(self, k).animate.set_value(o[k])
                          for k in ("ty", "tz", "dist", "elev", "cy", "camo")],
                        self.flen.animate.set_value(o["zoom"] * o["dist"]),
                        self.inner.animate(rate_func=early).set_value(0.0),
                        *extra, run_time=run_time, rate_func=smooth)
        self.flen.set_value(0.0)
        self.zoom.set_value(o["zoom"])

    def turn_to_window(self, run_time=2.6, extra=()):
        """Inside, after `look_inside`: turn round on the spot from the far
        wall to the near one, which becomes solid round a window, and look
        out. Ends where
        `go_inside` ends; `leave_window` takes us back out."""
        r, yc = 0.3, w.Y_FLOOR + 0.95
        self.flen.set_value(self._zoom() * self.dist.get_value())
        turn = lambda a: smooth(min(1.0, a / 0.8))
        # a longer lens than go_inside's, tilted down a little: the platform
        # is seen sliding, and one observer at a time fills the window
        self.scene.play(self.dist.animate.set_value(r), self.flen.animate.set_value(7.0),
                        self.tz.animate.set_value(0.0), self.ty.animate.set_value(yc),
                        self.elev.animate.set_value(4.5),
                        self.yaw.animate(rate_func=turn).set_value(180.0),
                        self.window.animate(rate_func=lambda a: smooth(max(0.0, (a - 0.3) / 0.7)))
                        .set_value(1.0),
                        self.inner.animate(rate_func=lambda a: smooth(max(0.0, (a - 0.3) / 0.7)))
                        .set_value(0.0),
                        *extra, run_time=run_time, rate_func=smooth)

    def leave_window(self, run_time=2.6, extra=()):
        """From the window view back out to the side view `look_inside`
        left, still riding."""
        self.go_outside(run_time=run_time, extra=extra)

    def hop(self, n=1, run_time=1.0):
        """In the track's picture: on to the next observer in line, before
        the train leaves the frame. The camera glides
        one spacing along the track and stands again; the pool moves with
        it. Rejected: a jump cut, which with identical observers and
        sleepers reads as the train jumping back."""
        self.scene.play(self.camg.animate.set_value(self.camg.get_value() + n * OBS_D),
                        run_time=run_time, rate_func=smooth)

    def stop(self, run_time=0.4):
        self.scene.play(self.arate.animate.set_value(0.0), self.spd.animate.set_value(0.0),
                        self.toss_rate.animate.set_value(0.0), run_time=run_time)

    def rewind(self, X=None, A=None, toss=None, run_time=2.0):
        """Run the world backward to an earlier state and stop there. While
        riding, the camera keeps its place on the train."""
        # a replay cut before its last arrival reads as a stutter: logged
        a_now = self.A.get_value()
        if self.flash is not None and A is not None and 0.05 < a_now < max(self.arrivals()):
            print(f"[replay] cut short at {self.scene.renderer.time:.2f} s: A {a_now:.2f} "
                  f"of {max(self.arrivals()):.2f}", flush=True)
        self.arate.set_value(0.0)
        self.spd.set_value(0.0)
        self.toss_rate.set_value(0.0)
        self.A_stop = None
        anims = []
        if A is not None:
            anims.append(self.A.animate.set_value(A))
        if X is not None:
            lock = self.flash is not None and self.flash["mode"] == "track"
            if not lock:
                anims.append(self.X.animate.set_value(X))
                if self.gain.get_value() > 0.5:
                    anims.append(self.camg.animate.set_value(
                        X + self.camg.get_value() - self.X.get_value()))
        if toss is not None:
            anims.append(self.toss.animate.set_value(toss))
        self.scene.play(*anims, run_time=run_time, rate_func=smooth)

    def switch(self, to, cam_x=None, run_time=1.0, extra=()):
        """Change observer in a stopped (usually rewound) world: a short
        glide to the new picture's framing while the corner marker changes.
        `to` is "track" (the camera stays on the ground, aimed at `cam_x`)
        or "train" (it rides with the train, centred on it)."""
        target = self.X.get_value() if to == "train" else cam_x
        self.scene.play(self.camg.animate.set_value(target),
                        self.who.animate.set_value(1.0 if to == "train" else 0.0),
                        *extra, run_time=run_time, rate_func=smooth)
        self.gain.set_value(1.0 if to == "train" else 0.0)

    def step_into(self, to, cam_x=None, fig_x=None, run_time=2.0, extra=(), appear=0.45,
                  settle=0.5):
        """Change observer in a stopped world: step into the other one's
        shoes. Their figure appears where they are; the camera flies there
        in a low arc and takes their place, and the figure fades as it
        settles. `to` is "track" (standing on the platform at `fig_x`,
        the camera aimed at `cam_x`) or "train" (riding with the train,
        the camera centred on it)."""
        sc = self.scene
        if to == "track":
            fig_x = cam_x if fig_x is None else fig_x
            self.obs = [fig_x]
            fig, target = self.fig_tr, cam_x
        else:
            fig, target = self.fig_tn, self.X.get_value()
        sc.play(fig.animate.set_value(1.0), run_time=appear)
        z0 = self.zoom.get_value()
        sc.play(self.camg.animate(rate_func=smooth).set_value(target),
                self.lift.animate(rate_func=lambda a: smooth(there_and_back(a))).set_value(1.0),
                self.who.animate(rate_func=smooth).set_value(1.0 if to == "train" else 0.0),
                *extra, run_time=run_time)
        self.gain.set_value(1.0 if to == "train" else 0.0)
        z1 = self.zoom.get_value()
        sc.play(fig.animate.set_value(0.0),
                self.zoom.animate(rate_func=there_and_back).set_value(z1 * 1.035),
                run_time=settle)

    def start_flash(self, mode, vf=0.0, pre=0.6, fx=None, marks=False):
        """Arm a flash `pre` seconds ahead. Track's picture: the train is
        locked to the flash's clock, the lamp at `fx` when it flashes."""
        if mode == "track":
            if fx is None:
                fx = self.X.get_value() + vf * pre
            self.flash = dict(mode="track", fx=fx, vf=vf)
        else:
            self.flash = dict(mode="train", fx=self.X.get_value(), vf=0.0)
        self.marks_on = marks
        self.A.set_value(-pre)

    def run(self, seconds, rate=1.0, spd=None, ramp=0.4, stop_after=0.6):
        """Let the flash's clock run (and, in the train's picture, the ground
        slide at `spd`). It slows to a stop `stop_after` seconds of flash
        time after the last arrival, so nothing drives out of the frame."""
        self.A_stop = None if stop_after is None else max(self.arrivals()) + stop_after
        anims = [self.arate.animate.set_value(rate)]
        if spd is not None:
            anims.append(self.spd.animate.set_value(spd))
        self.scene.play(*anims, run_time=ramp, rate_func=smooth)
        if seconds > ramp:
            self.scene.wait(seconds - ramp)

    def settle_marks(self, colour=FG):
        """Keep the flash's marks as settled marks (track's picture)."""
        for which in (-1, 1):
            xm = self.arrival_x(which)
            if xm is not None:
                self.marks.append((xm, colour))
