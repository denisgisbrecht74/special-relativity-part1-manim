"""Spacetime diagrams and the Lorentz transformation: the diagram, with the
stage as its moving "now" slice.

It opens on S2Meeting's last frame: the track's picture alone, rewound to
before the flash. The camera rises until it looks straight down; time runs,
and the stage climbs up the screen, leaving a copy of each picture behind
(one copy per stage height, so the copies stack edge to edge). The trail is
the diagram: the walls' lines lean, the light runs at 45 degrees. Then the
stage tilts back down and becomes the strip under the diagram: the picture
along the slice, the same-moment line.

  S3Stack   the stack, the lines named, the same-place line, the
            same-moment line (the slice), the slice at the rear arrival,
            the train's tilted line through both arrivals and its slope v/c

Numbers (c = 1 here, lengths in the stage's units): v = 0.6, the track
finds the train 4.8 long, the flash at the origin. Rear arrival at
(c t, x) = (1.5, -1.5), front at (6, 6), D = 7.5, c T = 4.5 = D v/c. The
stage's clock A (seconds) is c t / C with C = 1.6, as in sections 1 and 2.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from manim import *

import sfx
import spacetime as stx
import world as w
from narration import Cues
from stage3d import World, load_state, C, _fade, OBS_Z, OBS_D
from theme import ACCENT, FG, LIGHT, MUTED, SECOND, THIRD, ZoomScene

V = 0.6                                  # in units of c
S, OX, OY = 0.6, -1.1, -0.75             # diagram: screen = (OX + S x, OY + S c t), over the strip
S_BIG, OX_BIG, OY_BIG = 0.78, -2.6, -2.5  # the diagram alone, filling the frame
BIG = ValueTracker(0.0)                   # 0: over the stage strip, 1: alone (the strip faded)
XL, XR, TT = -4.0, 7.2, 7.3              # the diagram's box (x, x, c t)
STRIP_CY = -2.5                          # the strip's camera centre on screen
TB = -0.85                               # alone, the diagram reaches this far below the x axis: in your
                                         # view, my cut's far end lies at c t' = -0.6
BG_DARK = "#12131A"
BREATHE = 0.0                            # the strip's drift: off (no breathing camera)
U3 = 0.8                                 # the third observer, faster than the train
HALF = w.W                               # half the stage's depth: a copy is 2 W = 1.6 tall
# the stack turned in depth is seen this far from above (rad). A slice c t = k + v x is
# edge-on when tan(tilt) = v sin(yaw): at 0.45 it nearly is, and the
# train's tilted slice shows as a line
TILT3 = 0.85


def drive(scene, tracker, pts):
    """Animate `tracker` through (seconds from now, value) points: smooth
    from rest, through the points, to rest (monotone cubic)."""
    from scipy.interpolate import CubicHermiteSpline
    ts = np.array([0.0] + [p[0] for p in pts])
    vs = np.array([tracker.get_value()] + [p[1] for p in pts])
    d = np.diff(vs) / np.diff(ts)
    m = np.zeros(len(ts))
    for i in range(1, len(ts) - 1):
        if d[i - 1] * d[i] > 0:
            m[i] = 2.0 / (1.0 / d[i - 1] + 1.0 / d[i])
    sp = CubicHermiteSpline(ts, vs, m)
    T = float(ts[-1])
    scene.play(UpdateFromAlphaFunc(tracker, lambda mob, a: mob.set_value(float(sp(a * T)))),
               run_time=T, rate_func=linear)


_DX = [0.0]                              # the strip's breathing drift, shared by the diagram


def lay():
    """The diagram's scale and origin now, between over the strip and alone."""
    b = BIG.get_value()
    return S + b * (S_BIG - S), OX + b * (OX_BIG - OX), OY + b * (OY_BIG - OY)


def go_big(on=True):
    """The diagram grows to fill the frame and the stage strip makes room
    (its observer marker stays), or back."""
    return BIG.animate.set_value(1.0 if on else 0.0)


def low():
    """The diagram's lower edge now: the x axis over the strip, TB alone."""
    return TB * BIG.get_value()


def P(t, x):
    s, ox, oy = lay()
    return np.array([ox + s * x + _DX[0], oy + s * t, 0.0])


class SliceStage(World):
    """The stage, drawn as observer u sees it at its time `now` (c t): every
    position comes from the diagram's worldlines (spacetime.Flash), so the
    stage and the diagram cannot disagree. At u = 0 it draws exactly what
    the track's pane of section 2 drew; with `views` on, also the kerb, the
    track's observers and the passenger of sections 1 and 2."""

    def __init__(self, scene, t0, state="S2MeetingBottom"):
        self.F = stx.Flash(4.8, V)
        self.u3 = U3                           # the faster, green observer's speed
        self.u = ValueTracker(0.0)
        self.now = ValueTracker(0.0)
        self.x0 = 0.0
        self.copies = VGroup()
        self.copies_a = ValueTracker(1.0)
        self.flash_on = True                   # False: no flash
        # the observer views of sections 1 and 2 (the kerb, the track's
        # observers in line, the passenger), off until a scene comes down to
        # the stage close up (Part 2's ball). "You are here" follows the
        # observer: the passenger's pool at u = v, the track observer's at
        # u = 0 (seen only when the camera stands with one of them)
        self.views = ValueTracker(0.0)
        self.obs_x = 3.5                       # one track observer stands here (track's x, from the flash)
        super().__init__(scene, t0=t0)
        load_state(state, self)
        self.x0 = self.flash["fx"]             # the flash's place on this world's ground
        self.now.set_value(C * self.A.get_value())
        self.flash = None
        for t in (self.spd, self.gain, self.arate):
            t.set_value(0.0)
        self.under.append(lambda k: self.copies if self.copies_a.get_value() > 0.99
                          else _fade(self.copies.copy(), self.copies_a.get_value()))
        # sounds (sfx.py): the flash and its two arrivals, on this observer's clock
        sfx.Watch(scene, lambda: self.now.get_value() if self.flash_on else None,
                  self._slice_sounds, on=self._heard)

    def _slice_sounds(self, lo, hi):
        F, uu, k = self.F, self.u.get_value(), self.cam()

        def pan(line, tp):
            xp = line.at(tp, uu)
            return 0.0 if xp is None else sfx.pan_of(k, (self.x0 + xp, w.Y_MID, 0.0))
        out = []
        if self.lamp_on.get_value() > 0.5:
            out.append((0.0, "flash", pan(F.lamp, 0.0)))
        for ev, line in ((F.rear_event, F.rear), (F.front_event, F.front)):
            te = F.event_time(ev, uu)
            out.append((te, "hit", pan(line, te)))
        return out

    # --- what observer u sees at its time tp -------------------------------
    def _lit(self, ev, tp, uu):
        te = self.F.event_time(ev, uu)
        if tp < te or not self.flash_on:
            return 0.0
        return 0.45 + 0.55 * math.exp(-(tp - te) / C / 0.5)

    def _marks(self, k, tp, uu):
        F, out = self.F, VGroup()
        if not self.flash_on:
            return out
        for ev, ml in ((F.rear_event, F.mark_rear), (F.front_event, F.mark_front)):
            te = F.event_time(ev, uu)
            if te <= tp:
                out.add(w.track_mark(k, self.x0 + ml.at(tp, uu), age=(tp - te) / C))
        return out

    def _train_group(self, k, tp, uu):
        F, x0 = self.F, self.x0
        Lu = 6.0 / stx.gamma(stx.rel(V, uu))
        xl = x0 + F.lamp.at(tp, uu)
        tn = w.Train(k, xl, Lu)
        out = VGroup(tn.back(), tn.end(tn.x0, self._lit(F.rear_event, tp, uu)))
        a = self.views.get_value() * float(np.clip((Lu - 0.8) / 1.8, 0.0, 1.0))
        if a > 0.01:
            p = w.person(k, (xl - 1.7 * Lu / 6, w.Y_FLOOR, -0.35), ACCENT, h=0.95,
                         here=0.9 * self._who()[1])
            out.add(_fade(p, a) if a < 0.99 else p)
        lo = self.lamp_on.get_value()
        if lo > 0.01:
            lm = w.lamp(k, xl, math.exp(-tp / C / 0.35) if tp >= 0 and self.flash_on else 0.0)
            out.add(lm.set_opacity(lo) if lo < 0.99 else lm)
        if tp > 0 and self.flash_on:
            # the flash's light as its sphere only, cut to the car:
            # for every observer it is centred where the flash happened (the
            # origin) with radius c t'; its two ends are what reaches the walls
            out.add(w.car_sphere(k, x0, tp, xl - Lu / 2, xl + Lu / 2))
        out.add(tn.end(tn.x1, self._lit(F.front_event, tp, uu)), tn.front())
        return out

    def picture(self):
        k = self.cam()
        uu, tp = self.u.get_value(), self.now.get_value()
        gu = stx.gamma(uu)
        cx = k.t[0]
        ground = self.x0 + self.F.tf / gu - uu * tp     # a division under the front mark
        far = VGroup(w.track(k, ground, cx - 18, cx + 18, spacing=w.SLEEPER / gu))
        for f in self.under:
            far.add(f(k))
        far.add(self._marks(k, tp, uu))
        out = VGroup(far, self._train_group(k, tp, uu), self._kerb(k, tp, uu, gu))
        for f in self.over:
            out.add(f(k))
        al = self.alpha.get_value()
        vis = al * self.vis()
        if vis < 0.99:
            out = _fade(out, vis)
        # the observer marker stays while the strip makes room for the diagram
        b = self.badge_on.get_value() * al
        if b > 0.01:
            who, third = float(np.clip(uu / V, 0.0, 1.0)), float(np.clip((uu - V) / (self.u3 - V), 0.0, 1.0))
            for col, a in ((SECOND, 1 - who), (ACCENT, who * (1 - third)), (THIRD, third)):
                if a * b > 0.01:
                    out.add(w.person_icon(col, h=0.85, at=self.badge_xy, opacity=a * b))
        return out

    def _kerb(self, k, tp, uu, gu):
        """The track's kerb and its observers in line, OBS_D apart, as
        observer uu sees them at tp: at rest on the track, so at
        x/gamma - u t' (one of them stands at obs_x). The pool marks the one
        whose eyes the camera is, when we stand with the track."""
        out = VGroup()
        a = self.views.get_value()
        if a < 0.01:
            return out
        cx = k.t[0]
        pl = w.platform(k, 0.0, cx - 18, cx + 18, floor=self.floor_y)
        out.add(_fade(pl, a) if a < 0.99 else pl)
        me = self._who()[0]
        n0 = math.floor((gu * (cx - self.x0 + uu * tp) - self.obs_x) / OBS_D)
        for n in range(n0 - 3, n0 + 5):
            xo = self.x0 + (self.obs_x + n * OBS_D) / gu - uu * tp
            if abs(xo - cx) > 12:
                continue
            here = me * 0.9 * float(np.clip(1.0 - abs(xo - cx) / 2.5, 0.0, 1.0))
            p = w.person(k, (xo, w.Y_PLAT, OBS_Z), SECOND, h=1.05, here=here)
            out.add(_fade(p, a) if a < 0.99 else p)
        return out

    def _who(self):
        """(track, train): how much we are each one now, from u (a third,
        faster observer is neither)."""
        uu = self.u.get_value()
        who, third = float(np.clip(uu / V, 0.0, 1.0)), float(np.clip((uu - V) / (self.u3 - V), 0.0, 1.0))
        return 1.0 - who, who * (1.0 - third)

    def vis(self):
        """The strip makes room while the diagram fills the frame: it is gone
        before the growing diagram reaches it (and back only after)."""
        return max(0.0, 1.0 - 2.0 * BIG.get_value())

    def screen_dx(self):
        """How far the breathing camera moves things at the marks' depth
        (screen units), so the diagram can drift with the strip."""
        t = self.t0 + self.scene.renderer.time
        z = self._zoom()
        dx = self.breathe * 0.16 * math.sin(2 * math.pi * t / 11.0) * min(1.0, 1.25 / z)
        return -dx * z

    def snapshot(self, tp, cy):
        """The train, its light and the marks at time tp, frozen, as the
        camera draws it with its centre at cy (a copy left behind)."""
        keep = self.cy.get_value()
        self.cy.set_value(cy)
        k = self.cam()
        self.cy.set_value(keep)
        g = VGroup(self._marks(k, tp, 0.0), self._train_group(k, tp, 0.0))
        return _fade(g, 0.55)


class Diagram:
    """The spacetime diagram, redrawn every frame for observer u (full
    Lorentz), from the same worldlines as the stage. While it is first built,
    it is drawn only up to `top` (the stack's head)."""

    def __init__(self, scene, stage):
        self.st, self.F = stage, stage.F
        T = lambda v=0.0: ValueTracker(v)
        self.top = T(-1.0)
        self.axes, self.walls, self.lampl, self.light = T(), T(), T(), T()
        self.marks, self.events = T(), T()
        self.mark_grow = T()              # the marks' lines, grown up from their arrivals
        self.slice_a, self.tilt_a, self.tilt_k = T(), T(), T(1.5 - V * -1.5)
        self.glow = {n: T() for n in ("walls", "light", "events", "front", "rear", "slice",
                                      "tilt")}
        self.lab = {}                     # name -> (mobject builder, alpha tracker)
        self.dim = T(1.0)                 # the flash's lines (dimmed while a grid is turned)
        self.grid_tr, self.grid_tn = T(), T()
        self.vk = T(V)                    # the train's speed, for its grid (the speed knob)
        self.alpha = T(1.0)               # the whole diagram
        scene.add(always_redraw(self._drawn))

    def _drawn(self):
        _DX[0] = self.st.screen_dx() if self.st.breathe_z < 0.5 else 0.0
        a = self.alpha.get_value()
        if a < 0.01:
            return VGroup()
        out = self.draw()
        return out if a > 0.99 else _fade(out, a)

    def _wl(self, line, uu, top, colour, width, op):
        seg_ = _clip(*line.ends(uu, -20, 30), top)
        if seg_ is None or op < 0.01:
            return VGroup()
        (ta, xa), (tb, xb) = seg_
        return Line(P(ta, xa), P(tb, xb), color=colour, stroke_width=width) \
            .set_stroke(opacity=op)

    def draw(self):
        F, uu = self.F, self.st.u.get_value()
        top = min(TT, self.top.get_value())
        out = VGroup()
        out.add(self._grid(0.0, uu, SECOND, self.grid_tr.get_value()),
                self._grid(self.vk.get_value(), uu, ACCENT, self.grid_tn.get_value()))
        dm = self.dim.get_value()
        a = self.axes.get_value()
        if a > 0.01:
            out.add(Line(P(0, XL), P(0, XR), color=MUTED, stroke_width=2).set_stroke(opacity=a),
                    Line(P(0, XL), P(TT, XL), color=MUTED, stroke_width=2).set_stroke(opacity=a),
                    _axis_label("c\\,t", P(TT, XL), LEFT, UP).set_opacity(a),
                    _axis_label("x", P(0, XR), DOWN, RIGHT).set_opacity(a))
        g = self.glow
        # the marks' same-place lines, from their arrivals up
        m = self.marks.get_value() * dm
        if m > 0.01:
            for ln, ev in ((F.mark_rear, F.rear_event), (F.mark_front, F.front_event)):
                t_ev = ev[0]
                mg = self.mark_grow.get_value()
                # grown, it runs on and the diagram's edge cuts it
                # (cut at my top, it would end in mid-air once turned to your view)
                hi = t_ev + mg * (TT - t_ev) if mg < 0.999 else 40.0
                out.add(self._wl(stx.Line(ln.x0, 0.0, t_ev, hi), uu, top, FG, 2.5, 0.8 * m))
        for ln, wd, op, gk in ((F.rear, 4, 1.0, "walls"), (F.front, 4, 1.0, "walls"),
                               (F.lamp, 2, 0.45, "walls")):
            alpha = (self.walls if ln is not F.lamp else self.lampl).get_value() * dm
            gv = g[gk].get_value()
            if gv > 0.01:
                out.add(self._wl(ln, uu, top, ACCENT, 16, 0.25 * gv * alpha))
            out.add(self._wl(ln, uu, top, ACCENT, wd, op * alpha))
        la, gv = self.light.get_value() * dm, g["light"].get_value()
        for ln in (F.light_back, F.light_fwd):
            out.add(self._wl(ln, uu, top, LIGHT, 9 + 10 * gv, (0.18 + 0.2 * gv) * la),
                    self._wl(ln, uu, top, LIGHT, 4, la))
        e = self.events.get_value() * dm
        if e > 0.01:
            for ev, gk in ((F.rear_event, "rear"), (F.front_event, "front"), ((0.0, 0.0), None)):
                t_, x_ = stx.boost(ev[0], ev[1], uu)
                if t_ <= top + 1e-6:
                    gg = g["events"].get_value() + (g[gk].get_value() if gk else 0.0)
                    if gg > 0.01:
                        out.add(w.glow(P(t_, x_), FG, 0.4, strength=1.2 * gg))
                    out.add(Dot(P(t_, x_), radius=0.08, color=FG).set_opacity(e))
        out.add(self._slice(uu), self._tilted())
        for build, al in self.lab.values():
            av = al.get_value()
            if av > 0.01:
                out.add(_fade(build(), av) if av < 0.99 else build())
        return out

    def _slice(self, uu):
        a = self.slice_a.get_value()
        if a < 0.01:
            return VGroup()
        col = interpolate_color(ManimColor(SECOND), ManimColor(ACCENT), min(1.0, uu / V))
        y = self.st.now.get_value()
        if not -0.01 <= y <= TT + 0.01:
            return VGroup()
        gv = self.glow["slice"].get_value()
        p, q = P(y, XL), P(y, XR)
        return VGroup(Line(p, q, color=col, stroke_width=14 + 10 * gv)
                      .set_stroke(opacity=(0.15 + 0.2 * gv) * a),
                      Line(p, q, color=col, stroke_width=3.5).set_stroke(opacity=a))

    def _grid(self, ws, uu, colour, a, step=1.5):
        """The same-moment and same-place lines of an observer moving at ws
        (every `step`), drawn in observer uu's coordinates."""
        out = VGroup()
        if a < 0.01:
            return out
        for j in range(-14, 16):
            c = j * step
            for pts in (((c, -60.0), (c, 60.0)), ((-60.0, c), (60.0, c))):
                tr = [stx.boost(t, x, -ws) for t, x in pts]
                fr = [stx.boost(t, x, uu) for t, x in tr]
                seg_ = _clip(fr[0], fr[1], TT)
                if seg_ is None:
                    continue
                (ta, xa), (tb, xb) = seg_
                if abs(ta - tb) + abs(xa - xb) < 1e-3:
                    continue
                out.add(Line(P(ta, xa), P(tb, xb), color=colour, stroke_width=1.6)
                        .set_stroke(opacity=0.45 * a))
        return out

    def _tilted(self):
        a = self.tilt_a.get_value() * self.dim.get_value()
        if a < 0.01:
            return VGroup()
        k = self.tilt_k.get_value()
        seg_ = _clip((k + V * XL, XL), (k + V * XR, XR), TT)    # c t = k + v x
        if seg_ is None:
            return VGroup()
        (ta, xa), (tb, xb) = seg_
        gv = self.glow["tilt"].get_value()
        return VGroup(Line(P(ta, xa), P(tb, xb), color=ACCENT, stroke_width=14 + 10 * gv)
                      .set_stroke(opacity=(0.15 + 0.2 * gv) * a),
                      Line(P(ta, xa), P(tb, xb), color=ACCENT, stroke_width=3.5)
                      .set_stroke(opacity=a))

    def label(self, name, build):
        """A label redrawn every frame from `build` (it may follow the
        diagram); returns the animation that shows it."""
        al = ValueTracker(0.0)
        self.lab[name] = (build, al)
        return al.animate.set_value(1.0)

    def unlabel(self, name):
        return self.lab[name][1].animate.set_value(0.0)


def _axis_label(tex, at, side_strip, side_big):
    """An axis label beside the axis' end: where it was over the strip, and
    where it fits when the diagram fills the frame (clear of the observer
    marker and of the bottom edge)."""
    m = MathTex(tex, color=MUTED).scale(0.75)
    p0 = m.copy().next_to(at, side_strip, 0.15).get_center()
    p1 = m.copy().next_to(at, side_big, 0.15).get_center()
    return m.move_to(p0 + BIG.get_value() * (p1 - p0))


def _clip(a, b, top):
    """The segment a-b ((c t, x) pairs) clipped to the box below `top`."""
    (ta, xa), (tb, xb) = a, b
    lo, hi = 0.0, 1.0
    for p, q in ((-(tb - ta), ta - low()), (tb - ta, top - ta),
                 (-(xb - xa), xa - XL), (xb - xa, XR - xa)):
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            lo = max(lo, r)
        else:
            hi = min(hi, r)
    if lo > hi:
        return None
    return ((ta + lo * (tb - ta), xa + lo * (xb - xa)),
            (ta + hi * (tb - ta), xa + hi * (xb - xa)))


def _tex(s, col=FG, scale=0.7):
    return MathTex(s, color=col).scale(scale)


def strip_camera(st):
    """The stage as the strip under the diagram (camera locked: no
    breathing, so the strip stays lined up with the diagram)."""
    st.breathe = BREATHE
    st.breathe_z = 0.0
    for t, v in ((st.elev, 11.0), (st.dist, 14.0), (st.zoom, S), (st.ty, w.Y_TRACK),
                 (st.tz, w.W), (st.cy, STRIP_CY), (st.yaw, 0.0)):
        t.set_value(v)
    st.camg.set_value(st.x0 - OX / S)


def k_both(F):
    """The train's same-moment line through both arrivals: c t = k + v x."""
    return F.tr - V * -F.tr


def stack_end(st, D):
    """S3Stack's last frame."""
    F = st.F
    strip_camera(st)
    st.now.set_value(F.tr)
    st.alpha.set_value(0.35)
    D.top.set_value(TT)
    for t in (D.axes, D.walls, D.lampl, D.light, D.events, D.marks, D.mark_grow, D.slice_a,
              D.tilt_a):
        t.set_value(1.0)
    D.tilt_k.set_value(k_both(F))
    for name, build in labels_stack(st).items():
        D.label(name, build)
        D.lab[name][1].set_value(1.0)


def labels_stack(st):
    F = st.F
    return {
        "xconst": lambda: _tex(r"x = \mathrm{const}").next_to(P(TT - 0.42, F.mark_rear.x0),
                                                               RIGHT, 0.15),
        "D": lambda: _tex("D", SECOND).next_to(P(F.tr, 0.5 * (F.tf - F.tr)), DOWN, 0.12),
        "rise": lambda: VGroup(
            DashedLine(P(F.tr, F.tf), P(F.tf, F.tf), color=ACCENT, stroke_width=3,
                       dash_length=0.08),
            _tex(r"D\,\frac{v}{c}", ACCENT).next_to(P(0.5 * (F.tr + F.tf), F.tf), RIGHT, 0.15)),
        # at the line's upper end, past the front arrival, in the open
        # (at the left end the blue line ran through it)
        "slope": lambda: _tex(r"\frac{v}{c}", ACCENT).next_to(
            P(min(TT, k_both(F) + V * XR), min(XR, (TT - k_both(F)) / V)), RIGHT, 0.18),
    }


class S3Stack(ZoomScene):
    def construct(self):
        cue = Cues(self, "So how can we see both")
        st = SliceStage(self, cue.t0)
        D = Diagram(self, st)
        F = st.F
        breathe = ValueTracker(1.0)
        rise = ValueTracker(0.0)          # 1: the stage's centre follows the stack's head
        self.add_updater(lambda dt: setattr(st, "breathe", breathe.get_value()))

        def follow(dt):
            r = rise.get_value()
            if r > 0.01:
                st.cy.set_value(OY + S * max(0.0, st.now.get_value()))
        self.add_updater(follow)

        # the camera rises until it looks straight down on the stage: the
        # train is a strip, the flash's point at the diagram's origin
        self.play(st.elev.animate.set_value(89.5), st.dist.animate.set_value(40.0),
                  st.zoom.animate.set_value(S), st.ty.animate.set_value(w.Y_MID),
                  st.tz.animate.set_value(0.0), st.camg.animate.set_value(st.x0 - OX / S),
                  st.cy.animate.set_value(OY), breathe.animate.set_value(0.0),
                  run_time=1.9, rate_func=smooth)

        # time runs, and every moment leaves its copy behind (from
        # "Take my picture of the flash", stacked up by "on top of each other")
        cue("Take my picture of the flash")
        rise.set_value(1.0)
        D.top.set_value(-1.0)
        made = set()
        stack_at = [2 * HALF * j for j in range(5)]          # 0, 1.6, ... (edge to edge)

        def leave_copies(dt):
            tp = st.now.get_value()
            D.top.set_value(tp - HALF)
            for j, tk in enumerate(stack_at):
                if tp >= tk and j not in made:
                    made.add(j)
                    st.copies.add(st.snapshot(tk, OY + S * tk))
        self.add_updater(leave_copies)
        end = cue.peek("That is a lot to take in") - self.time - 0.3
        self.play(st.now.animate.set_value(TT), run_time=end, rate_func=linear)
        self.remove_updater(leave_copies)
        D.top.set_value(TT)
        rise.set_value(0.0)
        # the whole diagram at once, then back to the bare stack ("that is a lot
        # to take in" is said of the full diagram)
        cue("That is a lot to take in")
        k0 = D.tilt_k.get_value()
        D.tilt_k.set_value(k_both(F))
        full = ((D.axes, 1.0), (D.walls, 1.0), (D.lampl, 1.0), (D.light, 1.0), (D.events, 1.0),
                (D.marks, 1.0), (D.mark_grow, 1.0), (D.tilt_a, 1.0), (D.grid_tr, 0.9), (D.grid_tn, 0.9))
        self.play(*[t_.animate.set_value(v_) for t_, v_ in full], st.copies_a.animate.set_value(0.7),
                  st.alpha.animate.set_value(0.55), run_time=0.9, rate_func=smooth)
        cue("let's go through it piece by piece")
        self.play(*[t_.animate.set_value(0.0) for t_, _ in full], st.copies_a.animate.set_value(1.0),
                  st.alpha.animate.set_value(1.0), run_time=1.2, rate_func=smooth)
        D.tilt_k.set_value(k0)
        cue("Upward goes time")
        self.play(D.axes.animate.set_value(1.0), run_time=1.0)

        # the stage tilts back down: the strip under the diagram
        self.play(st.elev.animate.set_value(11.0), st.dist.animate.set_value(14.0),
                  st.ty.animate.set_value(w.Y_TRACK), st.tz.animate.set_value(w.W),
                  st.cy.animate.set_value(STRIP_CY), run_time=2.4, rate_func=smooth)
        st.breathe_z = 0.0                     # from here the diagram drifts with the strip

        # the lines, piece by piece as they are named: the
        # copies give way to the lines they make
        cue("The lamp and the two walls each draw a line")
        self.play(st.copies_a.animate.set_value(0.0), D.walls.animate.set_value(1.0),
                  D.lampl.animate.set_value(1.0), breathe.animate.set_value(BREATHE),
                  run_time=1.2)
        st.copies = VGroup()
        cue("The light draws two more")
        self.play(D.light.animate.set_value(1.0), run_time=1.2)
        # 45 degrees: c t to the side, c t up
        cue("it runs at 45 degrees")
        tri = lambda: VGroup(
            DashedLine(P(0.9, 0.9), P(0.9, 2.4), color=LIGHT, stroke_width=2.5, dash_length=0.08),
            DashedLine(P(0.9, 2.4), P(2.4, 2.4), color=LIGHT, stroke_width=2.5, dash_length=0.08),
            # low enough that the front wall's line passes right of the label
            _tex("c\\,t", LIGHT).next_to(0.5 * (P(0.9, 0.9) + P(0.9, 2.4)), DOWN, 0.1),
            _tex("c\\,t", LIGHT).next_to(0.5 * (P(0.9, 2.4) + P(2.4, 2.4)), RIGHT, 0.1))
        self.play(D.label("tri", tri), run_time=0.8)
        # a worldline: the lamp going through time, a dot running up its line
        run_up = {n: ValueTracker(-1.0) for n in ("lamp", "rear", "front")}

        def runners():
            out = VGroup()
            for n, colour in (("lamp", LIGHT), ("rear", ACCENT), ("front", ACCENT)):
                t = run_up[n].get_value()
                if 0.0 <= t <= TT:
                    p_ = P(t, getattr(F, n).at_track(t))
                    out.add(w.glow(p_, colour, 0.32, strength=1.1), Dot(p_, radius=0.08, color=colour))
            return out
        dots = always_redraw(runners)
        self.add(dots)
        cue("the path something draws through space and time")
        self.play(D.unlabel("tri"), run_up["lamp"].animate.set_value(TT), run_time=2.6, rate_func=linear)
        run_up["lamp"].set_value(-1.0)
        cue("And where the light meets a wall")
        self.play(D.events.animate.set_value(1.0), run_time=1.0)
        cue("our two events")
        self.play(D.glow["events"].animate(rate_func=there_and_back).set_value(1.2), run_time=1.2)
        # the whole picture: everything in it going through time at once
        cue("the stack is called a spacetime diagram")
        self.play(*[run_up[n].animate.set_value(TT) for n in run_up], run_time=2.8, rate_func=linear)
        self.remove(dots)

        # same-place lines
        cue("a line straight up is one place on the track")
        D.marks.set_value(1.0)
        self.play(D.mark_grow.animate.set_value(1.0), run_time=1.8, rate_func=smooth)
        L = labels_stack(st)
        cue("like a mark")
        self.play(D.label("xconst", L["xconst"]), run_time=0.8)

        # same-moment lines: the slice, and the strip is the picture along it
        cue("And a line straight across is one moment")
        self.play(D.slice_a.animate.set_value(1.0),
                  D.glow["slice"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        # a moment is read off clocks right on the spot: clocks along the
        # same-moment line, at every spot, all showing the same reading
        cue("read off my clocks right on the spot")
        row_on = ValueTracker(0.0)

        def clock_row():
            a = row_on.get_value()
            if a < 0.01:
                return VGroup()
            t = st.now.get_value()
            ang = -TAU * (t / C) / 8.0                     # one turn per 8 s, as in section 2
            out = VGroup()
            for xg in (-3.0, -0.5, 2.0, 4.5, 7.0):
                c_ = P(t, xg)
                out.add(Circle(radius=0.16, color=SECOND, stroke_width=2.5)
                        .set_fill(BG_DARK, 0.9).move_to(c_),
                        Line(c_, c_ + 0.13 * np.array([math.sin(-ang), math.cos(-ang), 0.0]),
                             color=FG, stroke_width=2.5))
            return _fade(out, a)
        row = always_redraw(clock_row)
        self.add(row)
        # "x = const" steps aside while the line sweeps past it
        self.play(row_on.animate.set_value(1.0), D.unlabel("xconst"), run_time=0.4)
        self.play(st.now.animate.set_value(4.2), run_time=1.6, rate_func=smooth)
        self.play(st.now.animate.set_value(6.6), run_time=1.4, rate_func=smooth)
        cue("so we call it a line of simultaneity")
        self.play(D.label("tconst", lambda: _tex(r"c\,t = \mathrm{const}", SECOND)
                          .next_to(P(st.now.get_value(), XR), RIGHT, 0.15)
                          .shift(LEFT * 0.0)), run_time=0.8)

        # through the rear arrival
        cue("Draw one through the rear arrival")
        self.play(row_on.animate.set_value(0.0), run_time=0.4)
        self.remove(row)
        self.play(st.now.animate.set_value(F.tr), run_time=2.0, rate_func=smooth)
        self.play(D.glow["front"].animate(rate_func=there_and_back).set_value(1.2),
                  D.label("xconst", L["xconst"]), run_time=1.2)
        cue("the rear wall lit up first")
        self.play(D.glow["rear"].animate(rate_func=there_and_back).set_value(1.2), run_time=1.2)

        # your two kinds of lines: your places lean with your
        # train, like your walls' worldlines; then your moment through both arrivals
        cue("You have the same two kinds of lines")
        self.play(D.unlabel("tconst"), st.alpha.animate.set_value(0.35), run_time=0.6)
        cue("Your places are lines leaning with your train")
        self.play(D.glow["walls"].animate(rate_func=there_and_back).set_value(1.2), run_time=1.4)
        cue("Both arrivals happen at the same moment for you")
        D.tilt_k.set_value(k_both(F))
        self.play(D.tilt_a.animate.set_value(1.0), run_time=1.0)
        self.play(D.glow["rear"].animate(rate_func=there_and_back).set_value(1.2),
                  D.glow["front"].animate(rate_func=there_and_back).set_value(1.2), run_time=1.2)
        # the slope said once; the climb D v/c^2 shown by the triangle only
        cue("It is tilted by v over c")
        self.play(D.label("slope", L["slope"]), run_time=0.7)
        self.play(D.label("D", L["D"]), run_time=0.5)
        self.play(D.label("rise", L["rise"]), run_time=0.6)
        # both moments in one picture: my level line and your tilted one
        cue("And there they are, both of our moments in one picture")
        self.play(D.glow["slice"].animate(rate_func=there_and_back).set_value(1.0),
                  D.glow["tilt"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.4)
        # the hint at the spheres: the flash's light lit
        cue("You might already guess what this means for our two spheres")
        self.play(D.glow["light"].animate(rate_func=there_and_back).set_value(1.2), run_time=2.0)
        cue.until("We can fill in all of your lines")


class S3Grids(ZoomScene):
    """All of the train's lines (spaced by slow clocks and short lengths),
    the speed knob on its grid, then the observer knob: the same events
    drawn from the train, where the track's lines tilt the other way."""

    def construct(self):
        cue = Cues(self, "We can fill in all of your lines")
        st = SliceStage(self, cue.t0)
        D = Diagram(self, st)
        stack_end(st, D)
        F = st.F
        G = stx.gamma(V)
        # from here the diagram is the subject: it fills the frame
        D.grid_tn.set_value(0.0)
        tn_t = ValueTracker(0.0)

        # the train's same-moment lines first, then its same-place lines
        def tn_lines(kind):
            def build():
                out = VGroup()
                for j in range(-14, 16):
                    c = 1.5 * j
                    pts = ((c, -60.0), (c, 60.0)) if kind == "t" else ((-60.0, c), (60.0, c))
                    tr = [stx.boost(t, x, -V) for t, x in pts]
                    seg_ = _clip(tr[0], tr[1], TT)
                    if seg_ is not None:
                        (ta, xa), (tb, xb) = seg_
                        out.add(Line(P(ta, xa), P(tb, xb), color=ACCENT, stroke_width=1.6)
                                .set_stroke(opacity=0.45))
                return out
            return build
        # the voice runs straight on ("all of your lines, just like mine"): the
        # diagram grows as your moments come in, your places on "just like mine"
        self.play(go_big(), *[D.unlabel(n) for n in ("D", "rise", "slope", "xconst")],
                  D.label("tn_t", tn_lines("t")),
                  run_time=max(0.8, min(1.6, cue.left("just like mine") - 0.05)), rate_func=smooth)
        cue("just like mine")
        self.play(D.label("tn_x", tn_lines("x")),
                  run_time=max(0.6, min(1.2, cue.left("and space them using what we found") - 0.45)))
        # hand the two over to the grid (the knobs redraw it)
        D.grid_tn.set_value(1.0)
        D.lab["tn_t"][1].set_value(0.0)
        D.lab["tn_x"][1].set_value(0.0)
        self.play(D.tilt_a.animate.set_value(0.0), run_time=0.4)

        # spaced by what we found: ticks further apart, lengths closer
        cue("and space them using what we found")
        self.play(D.grid_tr.animate.set_value(0.6),
                  run_time=max(0.4, min(0.8, cue.left("Your ticks come further apart") - 0.05)))
        cue("Your ticks come further apart")
        tg, lg = ValueTracker(0.0), ValueTracker(0.0)       # the coral dots lit as the reason is said
        ticks = lambda: VGroup(
            *[Dot(P(G * 1.5 * j, V * G * 1.5 * j), radius=0.07 + 0.05 * tg.get_value(), color=ACCENT)
              for j in range(1, 5) if G * 1.5 * j < TT],
            *[Dot(P(1.5 * j, 0.0), radius=0.07, color=SECOND) for j in range(1, 5)])
        self.play(D.label("ticks", ticks), run_time=0.8)
        cue("because your clocks run slow for me")
        self.play(tg.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        cue("And your places come closer together")
        lens = lambda: VGroup(
            *[Dot(P(0.0, 1.5 * j / G), radius=0.07 + 0.05 * lg.get_value(), color=ACCENT)
              for j in range(1, 5)],
            *[Dot(P(0.0, 1.5 * j), radius=0.07, color=SECOND) for j in range(1, 5)])
        self.play(D.label("lens", lens), run_time=0.8)
        cue("because your lengths are shorter for me")
        self.play(lg.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        # the same events, drawn from the train
        cue("Let's turn the whole picture to your view")
        self.play(D.unlabel("ticks"), D.unlabel("lens"), st.alpha.animate.set_value(1.0),
                  run_time=0.5)
        n0, n1 = st.now.get_value(), V * G * 0.0 + G * (F.tr - V * -F.tr) / 1.0
        # the slice moves onto the train's line through both arrivals (its c t' there)
        t_arr = F.event_time(F.rear_event, V)
        knob = ValueTracker(0.0)

        def turn(dt):
            a = knob.get_value()
            st.u.set_value(V * a)
            # the slice: from the track's rear arrival to the train's arrivals
            st.now.set_value((1 - a) * n0 + a * t_arr)
        self.add_updater(turn)
        t_eye = cue.schedule("Keep an eye on the events")

        def eye(dt):
            x = (self.time - t_eye) / 1.4
            D.glow["events"].set_value(math.sin(math.pi * x) if 0.0 <= x <= 1.0 else 0.0)
        self.add_updater(eye)
        self.play(knob.animate.set_value(1.0), run_time=max(2.0, cue.left("but each one is still the same event")), rate_func=smooth)
        self.remove_updater(eye)
        cue("but each one is still the same event")
        self.play(D.glow["events"].animate(rate_func=there_and_back).set_value(1.0),
                  run_time=1.2)
        cue("Your lines are now the straight ones")
        self.play(D.grid_tn.animate(rate_func=there_and_back).set_value(1.6), run_time=1.0)
        cue("and mine lean the other way")
        self.play(D.grid_tr.animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        cue("Each of us just lays our own lines")
        self.play(knob.animate.set_value(0.35), run_time=1.6, rate_func=smooth)
        self.play(knob.animate.set_value(1.0), run_time=1.6, rate_func=smooth)
        # back to the track's view, the slice at the rear arrival, for the lengths
        cue("is called their frame of reference")
        self.play(knob.animate.set_value(0.0),
                  run_time=max(1.2, cue.left("So, back to our smaller puzzle")), rate_func=smooth)
        self.remove_updater(turn)
        cue.until("So, back to our smaller puzzle")


def grids_end(st, D):
    """S3Grids' last frame: back in the track's view, both grids drawn."""
    F = st.F
    stack_end(st, D)
    for n in list(D.lab):
        D.lab[n][1].set_value(0.0)
    D.tilt_a.set_value(0.0)
    D.grid_tr.set_value(0.6)
    D.grid_tn.set_value(1.0)
    st.alpha.set_value(1.0)
    st.u.set_value(0.0)
    st.now.set_value(F.tr)
    BIG.set_value(1.0)


def observer_knob(scene, st, n_from=None, n_to=None):
    """A tracker that turns the observer from the track (0) to the train
    (1), the slice's time moving from n_from to n_to as it turns."""
    knob = ValueTracker(st.u.get_value() / V)
    a0 = knob.get_value()
    n0 = st.now.get_value() if n_from is None else n_from

    def turn(dt):
        a = knob.get_value()
        st.u.set_value(V * a)
        if n_to is not None and abs(a - a0) > 1e-9:
            # straight between the two ends of the turn
            st.now.set_value(n0 + (n_to - n0) * (a - a0) / ((1.0 if a0 < 0.5 else 0.0) - a0))
    scene.add_updater(turn)
    return knob, turn


class S3Strips(ZoomScene):
    """Lengths on the diagram: the train is a strip, its column of moments. The track's level slice
    cuts it at L; the train's tilted slice cuts the very same strip at L';
    the knob turns the picture to the train's view, where that cut lies
    level at full length. Then the stretch of track between the marks as a
    strip: the track's cut is its full length D; measured with the train's
    lines, the cut is D' = D/gamma, level and short in the train's view.

    Every cut is an event-to-event segment drawn through the boost, so it
    stays on the strips while the lines turn. On screen a tilted cut looks
    longer than it measures (the diagram is not Euclidean); the voice says
    "shorter" only where the cut lies level."""

    def construct(self):
        cue = Cues(self, "Lengths work the same way")
        st = SliceStage(self, cue.t0)
        D = Diagram(self, st)
        grids_end(st, D)
        F = st.F
        G = stx.gamma(V)
        t_arr = F.event_time(F.rear_event, V)          # the train's moment of the arrivals
        T_c = t_arr + 1.2                               # a later one, for the track's strip

        def band(x_at, colour, op):
            def build():
                uu = st.u.get_value()
                pts = []
                for which, tps in ((0, (low(), TT)), (1, (TT, low()))):
                    for tp in tps:
                        x = x_at[which](tp, uu)
                        pts.append(P(tp, float(np.clip(x, XL, XR))))
                return Polygon(*pts, stroke_width=0).set_fill(colour, op)
            return build
        train_band = band((lambda tp, uu: F.rear.at(tp, uu), lambda tp, uu: F.front.at(tp, uu)),
                          ACCENT, 0.16)
        track_band = band((lambda tp, uu: stx.Line(F.mark_rear.x0, 0.0).at(tp, uu),
                           lambda tp, uu: stx.Line(F.mark_front.x0, 0.0).at(tp, uu)),
                          SECOND, 0.12)
        hi = {n: ValueTracker(0.0) for n in ("L", "Lp", "D", "Dp")}

        def cut(name, a, b, colour, tex, side):
            """The segment between two track events, in the current view."""
            def build():
                uu = st.u.get_value()
                seg_ = _clip(stx.boost(*a, uu), stx.boost(*b, uu), TT)
                if seg_ is None:
                    return VGroup()
                p, q = P(*seg_[0]), P(*seg_[1])
                g = hi[name].get_value()
                return VGroup(Line(p, q, color=colour, stroke_width=16 + 10 * g)
                              .set_stroke(opacity=0.25 + 0.3 * g),
                              Line(p, q, color=colour, stroke_width=6),
                              # L at its far end, clear of the light's lines in both views
                              _tex(tex, colour).next_to(p + (0.78 if name == "L" else 0.5) * (q - p), side, 0.28 if name == "L" else 0.18))
            return build

        def moment(tp_track=None, tp_train=None, colour=FG):
            """A same-moment line across the box: the track's (c t = tp_track)
            or the train's (c t' = tp_train), in the current view."""
            def build():
                uu = st.u.get_value()
                if tp_track is not None:
                    a, b = (tp_track, XL - 30), (tp_track, XR + 30)
                else:
                    a, b = ((tp_train / G + V * x, x) for x in (XL - 30, XR + 30))
                seg_ = _clip(stx.boost(*a, uu), stx.boost(*b, uu), TT)
                if seg_ is None:
                    return VGroup()
                return Line(P(*seg_[0]), P(*seg_[1]), color=colour, stroke_width=3) \
                    .set_stroke(opacity=0.8)
            return build

        def pulse(*names):
            return [hi[n].animate(rate_func=there_and_back).set_value(1.0) for n in names]

        self.play(D.grid_tr.animate.set_value(0.2), D.grid_tn.animate.set_value(0.2),
                  D.slice_a.animate.set_value(0.0), D.tilt_a.animate.set_value(0.0),
                  run_time=0.8)
        # the train: not a line, a block of all its moments, drawn flat (3D only
        # for building the stack and for the cone); my moment cuts it at L, yours through the same block at L'
        xr, xf = F.rear.at_track(F.tr), F.front.at_track(F.tr)
        cue("In the diagram, the train is not just a train")
        self.play(D.glow["walls"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        cue("It is a whole block")
        self.play(D.label("train_band", train_band), run_time=1.0)
        cue("What I call its length is where my line of simultaneity")
        self.play(D.label("m_tr", moment(tp_track=F.tr, colour=SECOND)), run_time=0.8)
        cue("and that cut is L")
        self.play(D.label("L", cut("L", (F.tr, xr), (F.tr, xf), SECOND, "L", DOWN)), run_time=0.8)
        cue("You cut the same block along your own moment")
        self.play(D.label("m_tn", moment(tp_train=t_arr, colour=ACCENT)), run_time=0.8)
        cue("and your cut is the train's own length")
        self.play(D.label("Lp", cut("Lp", F.rear_event, F.front_event, ACCENT, "L'", UP + LEFT)),
                  run_time=0.8)
        # the train's view: its cut lies level, at full length
        knob, turn = observer_knob(self, st)
        cue("Turn the picture to your view")
        self.play(knob.animate.set_value(1.0),        # fits the gap (0.5 s short at 2.4)
                  run_time=max(1.4, min(2.4, cue.left("and your cut lies level") - 0.05)),
                  rate_func=smooth)
        cue("and your cut lies level")
        self.play(*pulse("Lp"), run_time=1.2)
        cue("Same train, two different moments")
        self.play(*pulse("L", "Lp"), run_time=1.4)
        # the warning, last: in your view, my cut is the
        # tilted one, and it looks the longer, though it is the shorter
        cue("Don't measure on the screen")
        self.play(*pulse("Lp"), run_time=1.0)
        cue("so here my cut looks long")
        self.play(*pulse("L"), run_time=1.2)
        cue("even though it is the shorter one")
        self.play(*pulse("L"), run_time=1.0)

        # the heart of the diagram:
        # both cuts lit, the view swung back to mine on "not things that happen
        # to the train", once through both slicings, the events on simultaneity
        cue("To me, this is the heart of the diagram")
        self.play(*pulse("L", "Lp"), run_time=1.4)
        cue("Short trains and slow clocks are not things")
        self.play(knob.animate.set_value(0.0), run_time=2.0, rate_func=smooth)
        cue("They are what you get when two observers slice the same events")
        self.play(knob.animate(rate_func=there_and_back).set_value(1.0),
                  run_time=max(1.5, min(3.0, cue.left("which goes all the way back") - 0.1)))
        cue("which goes all the way back to our relativity of simultaneity")
        self.play(D.glow["events"].animate(rate_func=there_and_back).set_value(1.2), run_time=1.2)
        # cleared, back to the grids' state, as S3Lorentz opens
        cue.until("Turning the picture from me to you", before=1.8)
        self.play(*[D.unlabel(n) for n in ("train_band", "L", "Lp", "m_tr", "m_tn")],
                  D.grid_tr.animate.set_value(0.6), D.grid_tn.animate.set_value(1.0),
                  D.slice_a.animate.set_value(1.0),
                  run_time=1.6, rate_func=smooth)
        self.remove_updater(turn)
        cue.until("Turning the picture from me to you")


TICK = 1.5                               # c t between two ticks of the two clocks
# the numbers stand above their ticks, between the two worldlines: the lines of
# simultaneity run through the ticks, level and tilted (through the 3s)
TICK_L, TICK_R = RIGHT + 0.6 * UP, LEFT + 0.6 * UP
G = stx.gamma(V)


def strip_clocks(st, clk):
    """On the stage: the track's clock at x = 0 (blue, under the bed) and
    the train's at its lamp (coral), reading in ticks (one tick a sixth of
    a turn), as observer u reads them at its time `now`."""
    F = st.F

    def clocks(k):
        a = clk.get_value()
        if a < 0.01:
            return VGroup()
        uu, tp = st.u.get_value(), st.now.get_value()
        x_tr = stx.Line(0.0, 0.0).at(tp, uu)
        t_track = tp / stx.gamma(uu)                   # its reading (c t)
        t_lamp = (tp / stx.gamma(uu)) / (1 - uu * V)   # the lamp's track time
        r_tn = t_lamp / G
        at = (st.x0 + x_tr, w.Y_TRACK - 0.78, w.W)
        out = VGroup(w.seg(k, (at[0], w.Y_TRACK - 0.2, w.W), (at[0], at[1] + 0.38, w.W),
                           SECOND, 2.5, 0.6),
                     w.dial(k, at, max(t_track, 0) / TICK / 6, SECOND, r=0.38),
                     w.dial(k, (st.x0 + F.lamp.at(tp, uu), w.Y_FLOOR + 1.0, w.W + 0.05),
                            max(r_tn, 0) / TICK / 6, ACCENT, r=0.42))
        return _fade(out, a)
    return clocks


def wline(st, D, colour, line):
    """A worldline, highlighted, in the current observer's coordinates."""
    def build():
        uu = st.u.get_value()
        return VGroup(D._wl(line, uu, TT, colour, 12, 0.2), D._wl(line, uu, TT, colour, 4.5, 1.0))
    return build


def ticks(st, colour, at, side):
    """Numbered ticks at = f(c t on the clock) -> track (c t, x)."""
    def build():
        out = VGroup()
        for j in range(1, 6):
            t_, x_ = stx.boost(*at(j * TICK), st.u.get_value())
            # only inside the box, fading over its last bit (ticks
            # sat past the top and the left edge while the picture turned)
            a_ = float(np.clip(min(TT - t_, x_ - XL, XR - x_) / 0.35, 0.0, 1.0))
            if a_ < 0.01:
                continue
            out.add(_fade(VGroup(Dot(P(t_, x_), radius=0.075, color=colour),
                                 _tex(str(j), colour, 0.7).next_to(P(t_, x_), side, 0.12)), a_))
        return out
    return build


class S3TwoClocks(ZoomScene):
    """Two clocks passing at the flash, each with its ticks on its own
    same-place line; read along the track's same-moment line, then along the
    train's (the knob makes it the slice): each finds the other slow."""

    def construct(self):
        cue = Cues(self, "So, back to our smaller puzzle")
        st = SliceStage(self, cue.t0)
        D = Diagram(self, st)
        F = st.F
        G = stx.gamma(V)
        # S3Grids' last frame, then cleared for the clocks
        grids_end(st, D)
        st.u.set_value(0.0)
        st.now.set_value(F.tr)
        # both grids and the slice as S3Grids leaves them, then dimmed (the seam)
        self.play(D.grid_tr.animate.set_value(0.2), go_big(False),
                  D.grid_tn.animate.set_value(0.2), D.marks.animate.set_value(0.25),
                  D.walls.animate.set_value(0.25), D.light.animate.set_value(0.25),
                  D.events.animate.set_value(0.0), run_time=1.0)

        clk = ValueTracker(0.0)
        st.over.append(strip_clocks(st, clk))

        cue("the two clocks")
        self.play(st.lamp_on.animate.set_value(0.0), clk.animate.set_value(1.0),
                  st.now.animate.set_value(0.0),
                  run_time=max(0.6, min(1.6, cue.left("Let them pass each other just as both show zero") - 0.05)),
                  rate_func=smooth)

        cue("Let them pass each other just as both show zero")
        self.play(D.label("l_tr", wline(st, D, SECOND, stx.Line(0.0, 0.0, 0.0))),
                  D.label("l_tn", wline(st, D, ACCENT, stx.Line(0.0, V, 0.0))), run_time=1.0)
        self.play(D.label("k_tr", ticks(st, SECOND, lambda c: (c, 0.0), TICK_L)),
                  D.label("k_tn", ticks(st, ACCENT, lambda c: (G * c, V * G * c), TICK_R)),
                  run_time=1.0)

        cue("Each tick is an event")
        self.play(D.lab["k_tr"][1].animate(rate_func=there_and_back).set_value(0.3),
                  D.lab["k_tn"][1].animate(rate_func=there_and_back).set_value(0.3), run_time=1.2)
        # tick three is tick three: an event, the same for everyone
        cue("A tick is a tick, for everyone")
        t3 = lambda: VGroup(w.glow(P(3 * TICK, 0.0), SECOND, 0.4, strength=1.2),
                            w.glow(P(G * 3 * TICK, V * G * 3 * TICK), ACCENT, 0.4, strength=1.2))
        self.play(D.label("t3", t3), run_time=0.6)
        self.wait(0.8)
        self.play(D.unlabel("t3"), run_time=0.6)

        # the track's moment: straight across, through its tick 3
        cue("and follow my line of simultaneity")
        self.play(st.now.animate.set_value(3 * TICK),
                  run_time=min(2.6, cue.left("It meets your worldline at an earlier tick") - 0.05),
                  rate_func=smooth)
        cue("It meets your worldline at an earlier tick")
        hit = lambda: w.glow(P(3 * TICK, V * 3 * TICK), ACCENT, 0.4, strength=1.3)
        self.play(D.label("hit_tn", hit), run_time=0.6)

        # the train's moment: tilted, through its tick 3; the knob makes it the slice
        cue("Now take any tick of your clock")
        D.tilt_k.set_value(3 * TICK / G)
        self.play(D.unlabel("hit_tn"), D.tilt_a.animate.set_value(1.0), run_time=0.8)
        cue("It meets my worldline at an earlier tick")
        hit2 = lambda: w.glow(P(3 * TICK / G, 0.0), SECOND, 0.4, strength=1.3)
        self.play(D.label("hit_tr", hit2), run_time=0.6)
        knob, turn = observer_knob(self, st)
        self.play(D.tilt_a.animate.set_value(0.0), D.unlabel("hit_tr"), run_time=0.4)
        cue("For you, my clock is slow")
        self.play(knob.animate.set_value(1.0),
                  run_time=max(1.5, min(3.0, cue.left("So how can both of us be right?") - 0.1)),
                  rate_func=smooth)
        # the question stands between the two clocks' worldlines
        # (no figures here, no numbers and no sentence)
        ask = ValueTracker(0.0)

        def question():
            a_ = ask.get_value()
            if a_ < 0.01:
                return VGroup()
            t_, uu = 4.05 * TICK, st.u.get_value()
            x_ = 0.5 * (stx.Line(0.0, 0.0, 0.0).at(t_, uu) + stx.Line(0.0, V, 0.0).at(t_, uu))
            return _fade(_tex("?", FG, 1.7 * (0.7 + 0.3 * a_)).move_to(P(t_, x_)), a_)
        D.label("ask", question)
        D.lab["ask"][1].set_value(1.0)
        cue("So how can both of us be right?")
        self.play(ask.animate.set_value(1.0), run_time=0.8)
        cue("The ticks never disagree")
        self.play(ask.animate.set_value(0.0),
                  D.lab["k_tr"][1].animate(rate_func=there_and_back).set_value(0.3),
                  D.lab["k_tn"][1].animate(rate_func=there_and_back).set_value(0.3), run_time=1.2)
        cue("We just pair them up along different moments")
        self.play(knob.animate.set_value(0.0), rate_func=smooth,
                  run_time=max(1.2, min(2.0, cue.left("and you along yours") - 0.05)))
        cue("and you along yours")
        self.play(knob.animate.set_value(1.0), rate_func=smooth,
                  run_time=max(1.2, min(2.0, cue.left("That is why both of us find the other slow") - 0.05)))
        # both moments in one picture, each through its own tick 3 and meeting
        # the other's clock earlier
        cue("That is why both of us find the other slow")

        def mine():
            uu = st.u.get_value()
            # from my tick 3 on (its number sits left of it)
            sg = _clip(stx.boost(3 * TICK, 0.0, uu), stx.boost(3 * TICK, XR + 30, uu), TT)
            return VGroup() if sg is None else \
                Line(P(*sg[0]), P(*sg[1]), color=SECOND, stroke_width=3).set_stroke(opacity=0.8)
        met = lambda: VGroup(
            w.glow(P(*stx.boost(3 * TICK, V * 3 * TICK, st.u.get_value())), ACCENT, 0.4, strength=1.3),
            w.glow(P(*stx.boost(3 * TICK / G, 0.0, st.u.get_value())), SECOND, 0.4, strength=1.3))
        self.play(D.label("mine", mine), run_time=0.6)
        self.play(D.label("met", met), run_time=0.6)
        # back to the grids' state (my view, the full diagram), as S3Strips
        # opens on it: lengths follow "the same way"
        cue.until("Lengths work the same way", before=2.2)
        self.play(D.unlabel("mine"), D.unlabel("met"), run_time=0.5)
        self.play(knob.animate.set_value(0.0), clk.animate.set_value(0.0),
                  *[D.unlabel(n) for n in ("l_tr", "l_tn", "k_tr", "k_tn")],
                  st.now.animate.set_value(F.tr), st.lamp_on.animate.set_value(1.0),
                  D.grid_tr.animate.set_value(0.6), D.grid_tn.animate.set_value(1.0),
                  D.marks.animate.set_value(1.0), D.walls.animate.set_value(1.0),
                  D.light.animate.set_value(1.0), D.events.animate.set_value(1.0),
                  go_big(), run_time=max(0.8, min(1.6, cue.left("Lengths work the same way") - 0.05)),
                  rate_func=smooth)
        self.remove_updater(turn)
        cue.until("Lengths work the same way")


def twoclocks_end(st, D):
    """S3TwoClocks' last frame (the train's view, the slice through the
    train clock's tick 3); returns the strip clocks' tracker."""
    F = st.F
    grids_end(st, D)
    BIG.set_value(0.0)
    D.grid_tr.set_value(0.2)
    D.grid_tn.set_value(0.2)
    for t in (D.marks, D.walls, D.light):
        t.set_value(0.25)
    D.events.set_value(0.0)
    st.lamp_on.set_value(0.0)
    st.u.set_value(V)
    st.now.set_value(3 * TICK)
    clk = ValueTracker(1.0)
    st.over.append(strip_clocks(st, clk))
    for name, build in (("l_tr", wline(st, D, SECOND, stx.Line(0.0, 0.0, 0.0))),
                        ("l_tn", wline(st, D, ACCENT, stx.Line(0.0, V, 0.0))),
                        ("k_tr", ticks(st, SECOND, lambda c: (c, 0.0), TICK_L)),
                        ("k_tn", ticks(st, ACCENT, lambda c: (G * c, V * G * c), TICK_R))):
        D.label(name, build)
        D.lab[name][1].set_value(1.0)
    return clk


EQ_X = 5.25                              # the equations' column, right of the diagram


class S3Lorentz(ZoomScene):
    """The Lorentz transformation, collected (x' and t' were
    found before, so nothing is derived here). One
    event E, read with both sets of lines while the observer knob turns
    to the train and back; x' = gamma (x - v t) and t' = gamma (t - v x/c^2)
    appear as the voice names where each comes from, framed as the Lorentz
    transformation; the reverse pair as the knob turns back.
    Rejected: re-deriving the pair on the diagram, which the viewer has by
    then seen twice.

    E: x' = 4.5 from the rear, c t' = 1.5 (train), drawn through the boost
    so it stays put on the events while the lines turn."""

    def construct(self):
        cue = Cues(self, "Turning the picture from me to you")
        st = SliceStage(self, cue.t0)
        D = Diagram(self, st)
        F = st.F
        grids_end(st, D)                                   # S3Strips' last frame
        O = (F.tr, -F.tr)                                  # (c t, x), track
        E = (O[0] + G * (1.5 + V * 4.5), O[1] + G * (4.5 + V * 1.5))
        # the diagram dimmed for the event (as lorentz_end leaves it for S3Answer)
        self.play(D.marks.animate.set_value(0.25), D.walls.animate.set_value(0.25),
                  D.light.animate.set_value(0.25), D.events.animate.set_value(0.0),
                  st.lamp_on.animate.set_value(0.0), run_time=0.8)
        self.play(D.grid_tr.animate.set_value(0.45), D.grid_tn.animate.set_value(0.45),
                  st.now.animate.set_value(E[0]), go_big(), run_time=1.2, rate_func=smooth)

        def e_dot():                      # E where the current observer draws it
            ev = stx.boost(E[0], E[1], st.u.get_value())
            return VGroup(w.glow(P(*ev), FG, 0.35, strength=1.0), Dot(P(*ev), radius=0.09, color=FG))
        cue("means nothing more than reading every event")
        self.play(D.label("E", e_dot), run_time=0.6)
        knob, turn = observer_knob(self, st, n_from=E[0], n_to=stx.boost(E[0], E[1], V)[0])
        # the knob turns slowly under the whole passage, on the narration's clock
        # (so the equations land on their words while the lines keep moving):
        # to the train until the reverse pair, back with it, then a slow sway
        s0 = self.time
        s1 = cue.peek("And going back, from you to me")

        def schedule(dt):
            t = self.time
            if t < s1:
                k_ = smooth(min(1.0, (t - s0) / max(1.0, s1 - s0)))
            else:
                k_ = 1.0 - smooth(min(1.0, (t - s1) / 2.4))
            knob.set_value(k_)
        self.add_updater(schedule)
        cue("Positions from length contraction")
        e1 = MathTex("x'", "=", r"\gamma\,(x - v\,t)").scale(0.8).move_to([EQ_X, 2.55, 0])
        e1[0].set_color(ACCENT)
        self.play(Write(e1), run_time=0.9)
        cue("and times from slow clocks and our delay")
        e2 = MathTex("t'", "=", r"\gamma\left(t - \frac{v\,x}{c^2}\right)").scale(0.8).move_to([EQ_X, 1.45, 0])
        e2[0].set_color(ACCENT)
        self.play(Write(e2), run_time=0.9)
        cue("are called the Lorentz transformation")
        frame = SurroundingRectangle(VGroup(e1, e2), color=FG, buff=0.22, stroke_width=2.5)
        self.play(Create(frame), run_time=0.8)

        # the other way round: v turned around, the knob turned back
        cue("And going back, from you to me")
        rev = reverse_pair(frame)
        self.play(FadeIn(rev, shift=DOWN * 0.1), run_time=0.9)
        cue("just with v the other way")
        self.play(rev.animate(rate_func=there_and_back).scale(1.08), run_time=1.0)
        # the cone, the answer to the first question, follows
        cue.until("And now we can finally answer", before=0.3)
        self.remove_updater(schedule)
        self.remove_updater(turn)
        knob.set_value(0.0)
        self.play(D.unlabel("E"), run_time=0.3)
        cue.until("And now we can finally answer")


def lorentz_pair():
    e1 = MathTex("x'", "=", r"\gamma\,(x - v\,t)").scale(0.8).move_to([EQ_X, 2.55, 0])
    e1[0].set_color(ACCENT)
    e2 = MathTex("t'", "=", r"\gamma\left(t - \frac{v\,x}{c^2}\right)").scale(0.8).move_to([EQ_X, 1.45, 0])
    e2[0].set_color(ACCENT)
    frame = SurroundingRectangle(VGroup(e1, e2), color=FG, buff=0.22, stroke_width=2.5)
    return VGroup(e1, e2, frame)


def reverse_pair(frame):
    rev = MathTex(r"x = \gamma\,(x' + v\,t')", r"\\",
                  r"t = \gamma\left(t' + \frac{v\,x'}{c^2}\right)").scale(0.75)
    return rev.next_to(frame, DOWN, 0.4)


class ConeView:
    """The flash's light cone in the stack, drawn on its own (the
    answer to the hook): an orthographic view of (c t, x,
    z), z across the track, that starts exactly on the flat diagram (yaw =
    tilt = 0, scale S_BIG, the origin where P puts it), can turn in depth,
    and look straight down the c t axis (tilt = pi/2: the shadow on my
    level, where each event is for me). `knob` (0..1) reads everything in
    the frame of an observer at knob * v (the Lorentz transformation): at 1,
    yours. The cone c t = sqrt(x^2 + z^2) is the same in every frame, so it
    is drawn as it is; the slices, rings and worldlines are boosted.

    Numbers (c = 1, v = 0.6, gamma = 1.25): my slice c t = 3 (the age of
    your slice, so the situation is symmetric) cuts a ring of radius 3 round x = 0, where the
    lamp flashed; seen from you it is the mirror image of yours seen from me;
    your slice c t = 2.4 + 0.6 x (your c t' = 3) cuts your ring of radius 3,
    in my coordinates (c t, x, z) = (1.25 (3 + 1.8 cos f), 1.25 (3 cos f +
    1.8), 3 sin f): it runs through both arrivals (x = -1.5 and 6). Seen
    from above it is the ellipse x = 2.25 + 3.75 cos f, z = 3 sin f,
    stretched by gamma along the motion, its centre x = 2.25 on the lamp's
    worldline (at c t = 3.75); in your frame it is the circle of radius 3
    round the lamp (x' = 0)."""

    def __init__(self, scene, F):
        self.F = F
        self.yaw, self.tilt = ValueTracker(0.0), ValueTracker(0.0)
        self.xc = ValueTracker(2.25)         # the x on the turn's upright line (moves with the view)
        self.s = ValueTracker(S_BIG)
        self.cx = ValueTracker(OX_BIG + S_BIG * 2.25)
        self.cy = ValueTracker(OY_BIG)
        self.knob = ValueTracker(0.0)
        self.on = ValueTracker(0.0)          # the whole drawing
        names = ("axes", "look", "cone", "lev", "ring_l", "mid_l", "til", "ring_t", "mid_t",
                 "events", "ref", "glow_l", "glow_t", "cone_dim")
        self.a = {n: ValueTracker(0.0) for n in names}
        self.cone_grow = ValueTracker(0.0)
        self.zext = 3.4
        self.k = k_both(F)
        self.g = stx.gamma(V)
        self.tk = self.k * self.g
        self.mob = always_redraw(self.draw)
        scene.add(self.mob)

    def view(self):
        return dict(s=self.s.get_value(), cx=self.cx.get_value(), cy=self.cy.get_value(),
                    yaw=self.yaw.get_value(), tilt=self.tilt.get_value())

    def proj(self, t, x, z, v=None):
        v = v or self.view()
        cy_, sy = math.cos(v["yaw"]), math.sin(v["yaw"])
        x0 = self.xc.get_value()
        xr = (x - x0) * cy_ - z * sy
        zr = (x - x0) * sy + z * cy_
        return np.array([v["cx"] + v["s"] * xr,
                         v["cy"] + v["s"] * (t * math.cos(v["tilt"]) - zr * math.sin(v["tilt"])), 0.0])

    def ev(self, t, x, z=0.0, v=None):
        """An event of mine, drawn in the frame the knob is at."""
        b = self.knob.get_value() * V
        t2, x2 = stx.boost(t, x, b) if b > 1e-6 else (t, x)
        return self.proj(t2, x2, z, v)

    def lamp_event(self):
        return self.g * self.tk, self.g * V * self.tk

    def draw(self):
        on = self.on.get_value()
        out = VGroup()
        if on < 0.01:
            return out
        v = self.view()
        A = {n: tr.get_value() * on for n, tr in self.a.items()}
        F, g, tk = self.F, self.g, self.tk
        th = np.linspace(0, TAU, 96, endpoint=False)
        q = lambda t, x, z=0.0: self.ev(t, x, z, v)
        # the axes: x along the bottom, c t up through the flash
        if A["axes"] > 0.01:
            out.add(Line(q(0, -3.6), q(0, 7.6)).set_stroke(FG, 2, 0.5 * A["axes"]),
                    Line(q(0, 0), q(TT, 0)).set_stroke(FG, 2, 0.35 * A["axes"]))
            out.add(_tex("x", FG, 0.7).move_to(q(0, 7.6) + RIGHT * 0.3).set_opacity(A["axes"]),
                    # the axis's name goes as the cone grows past it: its lines and the
                    # slices' edges ran through it
                    _tex(r"c\,t", FG, 0.7).move_to(q(TT, 0) + UP * 0.3)
                    .set_opacity(A["axes"] * (1.0 - smooth(min(1.0, 2.2 * self.cone_grow.get_value())))))
        # the cone: the same in every frame
        c = A["cone"] * (1 - 0.75 * A["cone_dim"])
        if c > 0.01:
            top = 6.3 * self.cone_grow.get_value()
            pr = lambda t, x, z: self.proj(t, x, z, v)
            for phi in np.linspace(0, TAU, 24, endpoint=False):
                out.add(Line(pr(0, 0, 0), pr(top, top * math.cos(phi), top * math.sin(phi)))
                        .set_stroke(LIGHT, 1.5, 0.3 * c))
            for h in np.arange(1.0, top + 1e-6, 1.0):
                pts = [pr(h, h * math.cos(f), h * math.sin(f)) for f in th]
                out.add(VMobject().set_points_as_corners(pts + pts[:1]).set_stroke(LIGHT, 1.5, 0.22 * c))
        if A["look"] > 0.01:                 # the flash's point and its light's two lines
            out.add(w.glow(q(0, 0), LIGHT, 0.5, strength=1.6 * A["look"]))
            for e in (F.rear_event, F.front_event):
                out.add(Line(q(0, 0), q(*e)).set_stroke(LIGHT, 5, 0.8 * A["look"]))
        Ze, xa, xb = self.zext, -3.5, 7.5
        if A["lev"] > 0.01:                  # my "now": c t = 3, as late for me as yours for you
            out.add(Polygon(q(tk, xa, -Ze), q(tk, xb, -Ze), q(tk, xb, Ze), q(tk, xa, Ze))
                    .set_stroke(SECOND, 2, 0.8 * A["lev"]).set_fill(SECOND, 0.12 * A["lev"]))
        if A["til"] > 0.01:                  # your "now": c t = 2.4 + 0.6 x
            k = self.k
            out.add(Polygon(q(k + V * xa, xa, -Ze), q(k + V * xb, xb, -Ze),
                            q(k + V * xb, xb, Ze), q(k + V * xa, xa, Ze))
                    .set_stroke(ACCENT, 2, 0.8 * A["til"]).set_fill(ACCENT, 0.12 * A["til"]))
        if A["events"] > 0.01:               # the two arrivals, across the train's width
            for e in (F.rear_event, F.front_event):
                ev_ = A["events"]             # above 1: lit
                out.add(Line(q(*e, -0.8), q(*e, 0.8))
                        .set_stroke(FG, 4 + 8 * max(0.0, ev_ - 1), min(1.0, ev_)))
        for name, lit in (("mid_l", None), ("mid_t", None)):
            a_ = A[name]
            if a_ < 0.01:
                continue
            if name == "mid_l":              # where the lamp flashed: my mark's worldline
                out.add(DashedLine(q(0, 0), q(TT, 0), dash_length=0.1).set_stroke(SECOND, 2.5, 0.85 * a_))
                p_ = q(tk, 0.0)
                col = SECOND
            else:                            # the lamp's worldline
                out.add(Line(q(0, 0), q(TT, V * TT)).set_stroke(ACCENT, 2.5, 0.85 * a_))
                p_ = q(*self.lamp_event())
                col = ACCENT
            out.add(w.glow(p_, col, 0.4, strength=1.3 * a_), Dot(p_, radius=0.09, color=col).set_opacity(a_))
        if A["ref"] > 0.01:                  # a circle of your ring's radius round the lamp, dashed
            lt, lx = self.lamp_event()
            b = self.knob.get_value() * V
            ct, cx = stx.boost(lt, lx, b) if b > 1e-6 else (lt, lx)
            pts = [self.proj(ct, cx + tk * math.cos(f), tk * math.sin(f), v) for f in th]
            out.add(DashedVMobject(VMobject().set_points_as_corners(pts + pts[:1]), num_dashes=48)
                    .set_stroke(FG, 2, 0.6 * A["ref"]))
        for name, pts_of, gl in (
                ("ring_l", lambda f: (tk, tk * math.cos(f), tk * math.sin(f)), "glow_l"),
                ("ring_t", lambda f: (g * (tk + V * tk * math.cos(f)), g * (tk * math.cos(f) + V * tk),
                                      tk * math.sin(f)), "glow_t")):
            a_ = A[name]
            if a_ < 0.01:
                continue
            pts = [q(*pts_of(f)) for f in th]
            hl = A[gl]
            if hl > 0.01:
                out.add(VMobject().set_points_as_corners(pts + pts[:1]).set_stroke(LIGHT, 16, 0.3 * hl * a_))
            out.add(VMobject().set_points_as_corners(pts + pts[:1]).set_stroke(LIGHT, 4, a_))
        return out


class S3Answer(ZoomScene):
    """The first question answered: the
    flash's light in the stack grows into a cone; my level slice cuts it in
    a ring round the spot where the lamp flashed; your tilted slice cuts the
    very same cone, and for me that cut is stretched: the camera looks
    straight down for a moment, without words (the shadow on my level,
    stretched by gamma, the lamp's worldline through its middle). Turned to
    your view (the Lorentz transformation, read in your frame) the cone is
    the same, your cut a perfect ring round the lamp, mine the stretched
    one. The landing's first paragraph stays on the cone (the stretched
    shadow is the marks). Then the one switch: the hook's two pictures, one
    flash, unchanged, held to the end of the section (`s3_recap.hook_hold`).
    Physics: `ConeView`."""

    def construct(self):
        cue = Cues(self, "And now we can finally answer")
        st = SliceStage(self, cue.t0)
        D = Diagram(self, st)
        F = st.F
        lorentz_end(st, D)
        pair = lorentz_pair()
        rev = reverse_pair(pair[2])
        self.add(pair, rev)
        cv = ConeView(self, F)
        A = cv.a
        # the question again: the box goes, the diagram's light lit
        cue("the two spheres")
        self.play(FadeOut(pair), FadeOut(rev), D.grid_tr.animate.set_value(0.0),
                  D.grid_tn.animate.set_value(0.0), run_time=1.0)
        cv.on.set_value(1.0)
        cue("Let's go back to 3D")
        self.play(A["look"].animate.set_value(1.0), A["axes"].animate.set_value(1.0),
                  D.alpha.animate.set_value(0.0), st.alpha.animate.set_value(0.0), run_time=0.8)
        # turned to 3D, the axes kept
        self.play(cv.yaw.animate.set_value(0.7), cv.tilt.animate.set_value(TILT3),
                  cv.s.animate.set_value(0.5), cv.cx.animate.set_value(0.2),
                  cv.cy.animate.set_value(-1.75), run_time=1.8, rate_func=smooth)
        cue("the flash's light grows into a cone")
        A["cone"].set_value(1.0)
        self.play(cv.cone_grow.animate.set_value(1.0), A["look"].animate.set_value(0.35),
                  run_time=2.2, rate_func=smooth)
        cue("each sphere is a ring")
        self.play(A["cone_dim"].animate(rate_func=there_and_back).set_value(-1.0), run_time=1.2)
        # my slice: a ring round where the lamp flashed
        cue("My moment cuts the cone in a ring")
        self.play(A["lev"].animate.set_value(1.0), run_time=0.8)
        self.play(A["ring_l"].animate.set_value(1.0), run_time=0.8)
        cue("around the spot where the lamp flashed")
        self.play(A["mid_l"].animate.set_value(1.0), run_time=0.8)
        # your slice, the very same cone
        cue("Your moment, tilted, cuts the very same cone")
        self.play(A["til"].animate.set_value(1.0), A["lev"].animate.set_value(0.35),
                  run_time=0.8)
        self.play(A["ring_t"].animate.set_value(1.0), A["events"].animate.set_value(1.0), run_time=0.8)
        # for me, stretched: a look straight down, without words (the shadow
        # on my level; my slice and ring put away); the round reference shows
        # the stretch, the lamp's worldline runs through its middle
        cue("that cut is stretched along the motion")
        self.play(cv.yaw.animate.set_value(0.0), cv.tilt.animate.set_value(PI / 2),
                  cv.s.animate.set_value(0.8), cv.cx.animate.set_value(0.0), cv.cy.animate.set_value(0.2),
                  cv.xc.animate.set_value(1.125), A["lev"].animate.set_value(0.0),
                  A["look"].animate.set_value(0.0), A["cone_dim"].animate.set_value(1.0),
                  A["axes"].animate.set_value(0.0), A["til"].animate.set_value(0.0),
                  run_time=1.8, rate_func=smooth)
        # both rings stay: mine, round, is the measure of the stretch
        self.play(A["glow_t"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        self.play(A["mid_t"].animate.set_value(1.0), run_time=0.7)
        # your view: the same events in your frame
        cue("Now turn the picture to your view")
        self.play(cv.knob.animate.set_value(1.0), cv.xc.animate.set_value(-1.125),
                  run_time=max(1.6, min(2.6, cue.left("The cone itself looks exactly the same") - 0.1)),
                  rate_func=smooth)
        cue("The cone itself looks exactly the same")
        self.play(A["cone_dim"].animate(rate_func=there_and_back).set_value(0.4), run_time=1.0)
        cue("But now your cut is a perfect ring around the lamp")
        self.play(A["glow_t"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        self.play(A["mid_t"].animate(rate_func=there_and_back).set_value(1.6), run_time=0.8)
        cue("and mine is the stretched one")
        self.play(A["glow_l"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        self.play(A["mid_l"].animate(rate_func=there_and_back).set_value(1.6), run_time=0.8)
        # the landing's first paragraph stays on the cone
        cue("Each of us sees the light at our own moment")
        self.play(A["glow_t"].animate(rate_func=there_and_back).set_value(1.0), run_time=0.9)
        cue("a perfect sphere around our own centre")
        # the turn fits the gap before the next words (2.1 s for 1.8 + 0.9)
        self.play(cv.knob.animate.set_value(0.0), cv.xc.animate.set_value(1.125), rate_func=smooth,
                  run_time=max(1.0, min(1.8, cue.left("The other one's sphere is never there") - 0.95)))
        self.play(A["glow_l"].animate(rate_func=there_and_back).set_value(1.0), run_time=0.9)
        cue("The other one's sphere is never there")
        self.play(A["glow_t"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        cue("Only its marks are")
        self.play(A["events"].animate(rate_func=there_and_back).set_value(2.0), run_time=1.2)
        cue("and that is why they came out stretched")
        self.play(A["glow_t"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        # the one switch: the hook's two pictures, unchanged, held to the end
        cue("Look at what that means for the picture we started with")
        from s3_recap import hook_hold
        self.play(cv.on.animate.set_value(0.0), run_time=0.6)
        self.remove(cv.mob)
        glow = hook_hold(self)
        cue("the light is the one thing we never had to change")
        self.play(glow["mine"].animate(rate_func=there_and_back).set_value(1.0),
                  glow["yours"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.4)
        # no push-in and no replay: the picture "unchanged, held to
        # the end"; the push-in pulled the spheres apart in a
        # still. Each sphere lights on the words that are about it
        # "our lengths": the moving thing in each picture shrinks by gamma,
        # and stays so to the end
        cue("our lengths")
        self.play(*glow["give_way"](), run_time=0.9, rate_func=smooth)
        cue("our postulate said that light moves at c for everyone")
        self.play(glow["mine"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.1)
        self.play(glow["yours"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.1)
        cue("And that is how both of us can be right")
        self.play(glow["mine"].animate(rate_func=there_and_back).set_value(1.0),
                  glow["yours"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.4)
        cue.until("So, what did we actually find")


def lorentz_end(st, D):
    """S3Lorentz's last frame (without the box, which the scene adds)."""
    F = st.F
    clk = twoclocks_end(st, D)
    BIG.set_value(1.0)
    for n in ("l_tr", "l_tn", "k_tr", "k_tn"):
        D.lab[n][1].set_value(0.0)
    clk.set_value(0.0)
    st.u.set_value(0.0)
    D.grid_tr.set_value(0.45)
    D.grid_tn.set_value(0.45)
    O = (F.tr, -F.tr)
    E = (O[0] + G * (1.5 + V * 4.5), O[1] + G * (4.5 + V * 1.5))
    st.now.set_value(E[0])
    return O, E
