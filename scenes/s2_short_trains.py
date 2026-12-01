"""Section 2, "Short trains and slow clocks": the two pictures, one over the
other, for the whole section. It opens on S1Panes'
last frame: the train's picture above (orange), the track's below (blue).

  S2Lengths   the marks take their observers' colours; the speed and the
              length turned (the rear marks never meet); one span L over each
              roof; L'; one factor shortening the moving thing in both
              pictures until the rear marks meet (gamma); all marks white, the
              divisions numbered, the same one under each mark in both
  S2Gamma     the four lengths beside the pictures, the algebra, gamma

Only the trains, the marks and the track are shown: the
platform and the people fade out; the corner figures say whose picture is
whose. Each picture is drawn at the moment the light reaches the front wall
and lined up at the front mark, which sits on division 10 in both.

Numbers (the knobs are sketches: no numbers on screen but the divisions).
v = 0.6 c, so the track finds D = L c^2/(c^2 - v^2) = 1.5625 L. One factor
f on both: the train is 6 f long in the track's picture, its marks 9.375 f
apart, and in the train's picture that stretch of track is 9.375 f^2: it
matches the train (6) at f = 0.8 = 1/gamma. The first try, the train alone:
f = 0.64 (= 1/gamma^2), the train 3.84 and the marks 6 apart below. Final:
L = 4.8, D = 7.5 (six divisions of 1.25), D' = 6 (six divisions of 1.0).
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from manim import *

import speakers
import world as w
from narration import Cues
from stage3d import World, save_state, load_state, C, OBS_D, _fade
from theme import ACCENT, FG, LIGHT, MUTED, SECOND, ZoomScene

V = 0.6 * C
K = 1.0 / (1.0 - 0.36)            # D = K L at 0.6 c (1.5625)
L0 = 6.0                          # the train's own length
N_FRONT = 10                      # the division under the front mark
TOP_Y, BOT_Y = 1.95, -1.55        # the two pictures (camera centres on screen)
FRONT_AT = 4.1
ZOOM = 0.86


class Panes:
    """The two pictures and the knobs that redraw them. Everything is set
    every frame from the knob trackers, so any knob can turn at any time."""

    def __init__(self, scene, t0):
        self.scene = scene
        self.top = World(scene, t0=t0)
        load_state("S1PanesTop", self.top)
        self.bot = World(scene, t0=t0)
        load_state("S1PanesBottom", self.bot)
        for v in (self.top, self.bot):
            v.fmark.set_value(0.0)          # the flash spot's mark is section 2's only
        top, bot = self.top, self.bot
        # where the front mark is on each picture's ground (a division)
        self.uF_t = top.flash["hits"]["1"]
        self.uF_b = bot.flash["fx"] + V * (3.0 / (C - V)) + 3.0
        # section 1 ends with the marks just stamped (the front ones, and in
        # the train's picture both) and the rear wall's way since the rear
        # mark drawn in coral: S2Lengths opens on that and lets it settle
        self.age0 = {("top", "front"): top.A.get_value() - top.arrivals()[1],
                     ("top", "rear"): top.A.get_value() - top.arrivals()[0],
                     ("bot", "front"): bot.A.get_value() - bot.arrivals()[1]}
        self.settle = ValueTracker(0.0)
        self.moved = ValueTracker(1.0)
        self.x_rear_wall = bot.X.get_value() - bot.L.get_value() / 2
        # freeze the light as it is in the last frame of section 1
        for wd in (top, bot):
            wd.lit_fixed = (wd.wall_lit(-1), wd.wall_lit(1))
            wd.flash = None
            wd.gain.set_value(0.0)
        top.ground0 = self.uF_t
        bot.ground0 = self.uF_b
        top.fig_tr.set_value(0.0)          # as S1Panes leaves it
        # the knobs
        self.beta = ValueTracker(0.6)     # the train's speed, v/c (S2Gamma's knob)
        self.Lk = ValueTracker(1.0)       # the train's length, in both pictures
        self.f_tr = ValueTracker(1.0)     # the train, in the track's picture only
        self.g_tn = ValueTracker(1.0)     # the train, in its own picture only
        self.s_top = ValueTracker(1.0)    # the track, in the train's picture
        self.blue_top = ValueTracker(0.0) # the track's marks shown in the train's picture
        self.orange_bot = ValueTracker(0.0) # the train's marks shown in the track's picture
        self.colour = ValueTracker(0.0)   # 0: white marks, 1: the pictures' colours
        self.merge = ValueTracker(0.0)    # 1: the rear marks agree, white again
        self.allwhite = ValueTracker(0.0) # 1: every mark white
        self.num_on = ValueTracker(0.0)   # the divisions' numbers
        self.num_hi = ValueTracker(0.0)   # the numbers under the marks, lit
        self.glow = ValueTracker(0.0)     # a pulse on the marks
        self.glow_w = {"top": ValueTracker(0.0), "bot": ValueTracker(0.0)}   # ... in one picture
        self.len_on = ValueTracker(0.0)   # the train's length spanned on its roof, in both
        self.len_w = {"top": ValueTracker(1.0), "bot": ValueTracker(1.0)}   # ... per picture
        self.cy_t = ValueTracker(top.cy.get_value())
        self.cy_b = ValueTracker(bot.cy.get_value())
        self.drop = ValueTracker(1.0)     # the dashed line down from the train's rear mark
        self.badge_up = ValueTracker(0.0) # 1: the lower picture's marker top left (alone)
        # the observer, turned continuously from the track (0) to the train (beta): the
        # lower picture becomes each observer's in turn
        self.obs = ValueTracker(0.0)
        # time running on from the moment both pictures show: each picture's
        # moving side slides by this much (the train's picture: the track
        # and its marks back; the track's: the train on)
        self.slide = ValueTracker(0.0)
        # how far each train has run on past its arrivals when S1Panes stops
        # (0 in every later scene; S2Lengths opens on it and lets it go)
        self.lead = ValueTracker(0.0)
        self.labels = {}
        self.free = False                 # True: each picture's flash clock drives its train
        # the train's velocity in my picture while it stands still (an
        # arrow only where the motion cannot be seen): it comes in whenever the slide stops and goes while the
        # picture moves, and with the lower picture turned to the train's
        self.vel = ValueTracker(1.0)      # 0: no arrow at all
        self._still = 1.0
        self._sl_prev = None
        for wd in (top, bot):
            wd.under.append(self._marks_layer(wd))
            wd.under.append(self._numbers_layer(wd))
            wd.over.append(self._length_layer(wd))
        scene.add_updater(self._update)
        self._update(0)
        self.drop_line = always_redraw(self._drop)
        scene.add(self.drop_line)

    def resolved(self):
        """The knobs as S2Lengths leaves them: gamma found, every mark white,
        the divisions numbered and the ones under the marks lit."""
        for t, v in ((self.Lk, 1.0), (self.f_tr, 0.8), (self.g_tn, 1.0), (self.s_top, 0.8),
                     (self.blue_top, 0.0), (self.colour, 1.0), (self.merge, 1.0),
                     (self.allwhite, 1.0), (self.num_on, 1.0), (self.num_hi, 1.0),
                     (self.drop, 0.0), (self.cy_t, TOP_Y), (self.cy_b, BOT_Y)):
            t.set_value(v)
        self.settle.set_value(1.0)
        self.moved.set_value(0.0)
        for wd in (self.top, self.bot):
            wd.plat_on.set_value(0.0)
            wd.lamp_on.set_value(0.0)
        self.top.fig_tn.set_value(0.0)
        self._update(0)

    # --- the state, from the knobs -----------------------------------------
    def K(self):
        """D = K L, the light experiment at this speed."""
        b = self.beta.get_value()
        return 1.0 / (1.0 - b * b)

    def lb_track(self):
        """The train's length in the track's picture (the knobs' L)."""
        return L0 * self.Lk.get_value() * self.f_tr.get_value()

    def lengths(self):
        """(the train in the lower picture, in the upper). With the observer knob
        turned to u, the lower picture is u's: the train L' sqrt(1 - rel^2), rel its
        speed for u (the knobs' track factor f_tr carried along)."""
        Lb = self.lb_track()
        u = self.obs.get_value()
        if u > 1e-6:
            b = self.beta.get_value()
            rel = (b - u) / (1.0 - b * u)
            Lb *= math.sqrt(1.0 - rel * rel) / math.sqrt(1.0 - b * b)
        Lt = L0 * self.Lk.get_value() * self.g_tn.get_value()
        return Lb, Lt

    def track_f(self):
        """The track's lengths in the lower picture: 1 for the track, shorter for u."""
        u = self.obs.get_value()
        return math.sqrt(1.0 - u * u)

    def _update(self, dt):
        top, bot = self.top, self.bot
        Lb, Lt = self.lengths()
        bot.L.set_value(Lb)
        top.L.set_value(Lt)
        sl = self.slide.get_value()
        if not self.free:
            ld = self.lead.get_value()
            bot.X.set_value(self.uF_b - Lb / 2 + sl + ld)
            top.X.set_value(self.uF_t - Lt / 2 + sl + ld)
        top.spacing.set_value(w.SLEEPER * self.s_top.get_value())
        u = self.obs.get_value()
        if u > 1e-6 or bot.spacing.get_value() != w.SLEEPER:
            bot.spacing.set_value(w.SLEEPER * self.track_f())
            bot.who.set_value(u / self.beta.get_value())
        for wd, cy, uF in ((top, self.cy_t, self.uF_t), (bot, self.cy_b, self.uF_b)):
            wd.cy.set_value(cy.get_value())
            wd.zoom.set_value(ZOOM)
            if not self.free:
                wd.camg.set_value(uF - FRONT_AT / ZOOM + (sl if wd is top else 0.0))
        bu = self.badge_up.get_value()
        bot.badge_xy = np.array([-6.55, (1 - bu) * (self.cy_b.get_value() + 1.15) + bu * 3.25,
                                 0.0])
        moving = self.free or (self._sl_prev is not None and abs(sl - self._sl_prev) > 1e-5)
        self._sl_prev = sl
        rate = 3.0 * max(dt, 0.0)
        self._still = max(0.0, self._still - rate) if moving else min(1.0, self._still + rate)
        who = bot.who.get_value()
        bot.v_on.set_value(self.vel.get_value() * self._still * (1 - who) * self.f_tr.get_value())
        bot.v_len.set_value(3.0 * self.beta.get_value())
        top.v_on.set_value(0.0)
        # and the track's in yours
        top.tv_on.set_value(self.vel.get_value() * self._still)
        top.v_len.set_value(3.0 * self.beta.get_value())

    def marks(self, wd):
        """(x on that picture's ground, colour, which) for the marks drawn."""
        Lb, Lt = self.lengths()
        c, m, a = self.colour.get_value(), self.merge.get_value(), self.allwhite.get_value()

        def col(base, merging=False):
            k = c * (1 - a) * (1 - (m if merging else 0.0))
            return interpolate_color(ManimColor(FG), ManimColor(base), k)

        if wd is self.bot:
            xr = self.uF_b - self.K() * self.lb_track() * self.track_f()
            out = [(self.uF_b, col(SECOND), "front"), (xr, col(SECOND, True), "rear")]
            if self.orange_bot.get_value() > 0.01:
                # the train's rear mark, on my track: the train's own length
                # on its picture's (shortened) track, in my track's units
                out.append((self.uF_b - Lt / self.s_top.get_value(), col(ACCENT, True), "orange_rear"))
            return out
        out = [(self.uF_t, col(ACCENT), "front"), (self.uF_t - Lt, col(ACCENT, True), "rear")]
        if self.blue_top.get_value() > 0.01:
            xr = self.uF_t - self.K() * Lb * self.s_top.get_value()
            out.append((xr, col(SECOND, True), "blue_rear"))
        return out

    def mark_age(self, wd, which):
        """None: a settled mark. While the flash runs live: the time since
        the light made it (< 0: not made yet)."""
        if not self.free or which not in ("front", "rear"):
            a0 = self.age0.get(("top" if wd is self.top else "bot", which))
            st = self.settle.get_value()
            if a0 is None or st > 0.99 or which not in ("front", "rear"):
                return None
            return a0 + st * 0.5
        tr, tf = wd.arrivals()
        return wd.A.get_value() - (tf if which == "front" else tr)

    def _marks_layer(self, wd):
        def layer(k):
            out = VGroup()
            for x, col, which in self.marks(wd):
                age = self.mark_age(wd, which)
                if age is not None and age < 0:
                    continue
                m = w.track_mark(k, x, age=age)
                if which in ("blue_rear", "orange_rear"):
                    a = (self.blue_top if which == "blue_rear" else self.orange_bot).get_value()
                    for sm in m.family_members_with_points():
                        sm.set_stroke(opacity=sm.get_stroke_opacity() * a, family=False)
                        sm.set_fill(opacity=sm.get_fill_opacity() * a, family=False)
                m.set_color(col)
                g = self.glow.get_value() + self.glow_w["top" if wd is self.top else "bot"].get_value()
                if g > 0.01:
                    m.add_to_back(w.glow(m[-1].get_center(), col, 0.5, strength=1.3 * g))
                out.add(m)
            if wd is self.bot and self.moved.get_value() > 0.01:
                xr = self.uF_b - self.K() * self.lb_track()
                out.add_to_back(w.bed_segment(k, xr, self.x_rear_wall, ACCENT, lane=1,
                                              opacity=self.moved.get_value()))
            if wd is self.top and self.blue_top.get_value() > 0.01:
                # the stretch of track between the blue marks, in the train's picture
                xr = self.uF_t - self.K() * self.lengths()[0] * self.s_top.get_value()
                out.add_to_back(w.bed_segment(k, xr, self.uF_t, SECOND, lane=1,
                                              opacity=0.8 * self.blue_top.get_value()))
            return out
        return layer

    def _length_layer(self, wd):
        """The train's length L over its roof, wall to wall, held to the train."""
        lab0 = MathTex("L", color=ACCENT).scale(0.8)

        def layer(k):
            a = self.len_on.get_value() * self.len_w["top" if wd is self.top else "bot"].get_value()
            if a < 0.01:
                return VGroup()
            uF = self.uF_t if wd is self.top else self.uF_b
            y = w.Y_FLOOR + w.CAR_H + 0.22
            pa, pb = k((uF - wd.L.get_value(), y, w.W)), k((uF, y, w.W))
            sp = VGroup(Line(pa, pb, color=ACCENT, stroke_width=3),
                        *[Line(e + DOWN * 0.12, e + UP * 0.12, color=ACCENT, stroke_width=3)
                          for e in (pa, pb)])
            # beside the span: above it, the top picture's label left the frame
            return _fade(VGroup(sp, lab0.copy().next_to(sp, RIGHT, 0.15)), a)
        return layer

    def _numbers_layer(self, wd):
        cache = {}

        def label(n):
            if n not in cache:
                cache[n] = MathTex(str(n)).scale(0.7)
            return cache[n]

        def layer(k):
            a = self.num_on.get_value()
            out = VGroup()
            if a < 0.01:
                return out
            sp = wd.spacing.get_value()
            uF = self.uF_t if wd is self.top else self.uF_b
            under = {round((x - uF) / sp) + N_FRONT for x, _, which in self.marks(wd)
                     if which in ("front", "rear")}
            for j in range(-14, 6):
                n = N_FRONT + j
                p = k((uF + j * sp, w.Y_TRACK - 0.78, w.W))
                if abs(p[0]) > 6.9 or n < 0:
                    continue
                hi = self.num_hi.get_value() if n in under else 0.0
                m = label(n).move_to(p)
                m.set_color(interpolate_color(ManimColor(MUTED), ManimColor(FG), hi))
                m.set_opacity(a * (0.75 + 0.25 * hi))
                out.add(m)
            return out
        return layer

    def _drop(self):
        """A dashed line down from the train's rear mark, to see whether the
        rear marks line up."""
        a = self.drop.get_value()
        if a < 0.01:
            return VGroup()
        kt, kb = self.top.cam(), self.bot.cam()
        Lt = self.lengths()[1]
        p = kt((self.uF_t - Lt, w.Y_TRACK - 0.36, w.W))
        q = kb((self.uF_b, w.Y_TRACK - 0.36, w.W))
        return DashedLine(p, np.array([p[0], q[1], 0]), color=ACCENT, stroke_width=3,
                          dash_length=0.12).set_stroke(opacity=0.7 * a)


class S2Lengths(ZoomScene):
    """The lengths that make the marks agree. The two pictures as S1Panes left them, each picture's
    marks in its observer's colour (blue mine, orange yours); only the
    trains, the marks and the track.

      the speed, once more         turned and back: the situation we picked
      the length, in both          both rear marks move along; never meet
      one span L over each roof    pointed at as the voice explains why the
                                   two lengths need not be equal (each
                                   picture one moment); the tracks glow for
                                   the other way round; L' named
      one factor, both pictures    the other observer's marks come in; the
                                   train shrinks in my picture, the track
                                   with its blue marks in yours: in yours the
                                   orange marks stay at the train's ends and
                                   only the blue ones move; in mine both
                                   move toward each other (the stretch you
                                   marked is longer on my track). At 0.8 =
                                   1/gamma they agree in both: gamma
      all marks white              the divisions numbered only now, as they
                                   are counted; the same one under each mark
      the observer turned          the lower picture becomes each observer's
                                   in turn (length contraction), and back

    Rejected: the train shrinking alone, the train growing in its
    own picture, the factor held while the starting length turns, both
    pictures running on and winding back, the overshoot and the split."""

    def construct(self):
        cue = Cues(self, "Where is the mistake?")
        P = Panes(self, cue.t0)
        top, bot = P.top, P.bot
        # the trains where S1Panes stopped them, no velocity arrow yet
        # (the seam); the arrow comes in with the settling
        P.lead.set_value(P.x_rear_wall - (P.uF_b - L0))
        P.vel.set_value(0.0)
        P._update(0)
        # S1Panes ends on each picture's observer asking ("?"); it fades as
        # the voice turns from the mistake to what is missing
        ask = ValueTracker(1.0)
        self.add(speakers.badge_ask(top, ACCENT, ask), speakers.badge_ask(bot, SECOND, ask))
        self.play(P.settle.animate.set_value(1.0), P.moved.animate.set_value(0.0),
                  P.lead.animate.set_value(0.0), P.vel.animate.set_value(1.0), run_time=1.0)
        # only the trains, the marks and the track; the marks take their
        # observers' colours
        self.play(top.plat_on.animate.set_value(0.0), bot.plat_on.animate.set_value(0.0),
                  top.fig_tn.animate.set_value(0.0), top.lamp_on.animate.set_value(0.0),
                  bot.lamp_on.animate.set_value(0.0),
                  P.cy_t.animate.set_value(TOP_Y), P.cy_b.animate.set_value(BOT_Y),
                  P.colour.animate.set_value(1.0), run_time=1.6, rate_func=smooth)

        cue("let's make sure the marks really cannot agree")
        self.play(ask.animate.set_value(0.0), run_time=0.8)

        # the speed knob once more, in the track's picture: its rear mark
        # moves; then back, since the speed is the situation we chose
        def v_readout():
            return VGroup(MathTex("v", "=").scale(0.75),
                          DecimalNumber(P.beta.get_value(), num_decimal_places=2).scale(0.75),
                          MathTex("c").scale(0.75)).arrange(RIGHT, buff=0.12) \
                .move_to([-4.6, BOT_Y + 1.25, 0])
        cue("We saw it a moment ago")
        ro_v = always_redraw(v_readout)
        self.play(FadeIn(ro_v), run_time=0.5)
        self.play(P.beta.animate.set_value(0.3),
                  run_time=max(1.2, min(2.4, cue.left("The speed is just the situation") - 0.1)),
                  rate_func=smooth)
        cue("The speed is just the situation")
        self.play(P.beta.animate.set_value(0.6), run_time=1.6, rate_func=smooth)
        cue("But what about the length?")
        self.play(FadeOut(ro_v), run_time=0.6)

        # the train's length, in both pictures
        cue("When we change it, the train grows and shrinks")
        self.play(P.Lk.animate.set_value(0.72), run_time=1.6, rate_func=smooth)
        self.play(P.Lk.animate.set_value(1.18), run_time=2.0, rate_func=smooth)
        self.play(P.Lk.animate.set_value(1.0), run_time=1.2, rate_func=smooth)
        cue("But what if it is not?")
        self.play(P.g_tn.animate(rate_func=there_and_back).set_value(1.06), run_time=1.2)

        # what we never questioned: one length L, the same in both pictures
        cue("I know, that sounds strange")
        self.play(P.len_on.animate.set_value(1.0), P.drop.animate.set_value(0.0), run_time=0.8)
        # why the length differs: it is not the same moment. Each picture is one
        # moment for one of us: its corner marker lit, yours then mine
        bg = {"top": ValueTracker(0.0), "bot": ValueTracker(0.0)}

        def badge_glow():
            out = VGroup()
            for n, wd, col in (("top", top, ACCENT), ("bot", bot, SECOND)):
                a = bg[n].get_value()
                if a > 0.01 and wd.badge_on.get_value() > 0.01:
                    out.add(w.glow(np.array(wd.badge_xy, dtype=float), col, 0.7, strength=1.3 * a))
            return out
        badge_layer = always_redraw(badge_glow)
        self.add(badge_layer)
        cue("Each one is a single moment")
        self.play(bg["top"].animate(rate_func=there_and_back).set_value(1.0), run_time=0.8)
        self.play(bg["bot"].animate(rate_func=there_and_back).set_value(1.0), run_time=0.8)
        self.remove(badge_layer)
        cue("For you, the train stands still")
        self.play(P.len_w["bot"].animate.set_value(0.3), run_time=0.6)
        cue("For me, it moves past")
        self.play(P.len_w["bot"].animate.set_value(1.0), P.len_w["top"].animate.set_value(0.3),
                  run_time=0.6)
        # the moving train's two ends in my picture: lit together (blue, my
        # moment), then one after the other (coral, two of your moments)
        ends = {"rear": ValueTracker(0.0), "front": ValueTracker(0.0)}
        ends_col = ValueTracker(0.0)

        def end_glows(k):
            Lb = P.lengths()[0]
            col = interpolate_color(ManimColor(SECOND), ManimColor(ACCENT), ends_col.get_value())
            out = VGroup()
            for name, x in (("rear", P.uF_b - Lb), ("front", P.uF_b)):
                a = ends[name].get_value()
                if a > 0.01:
                    p_ = k((x, w.Y_MID, w.W))
                    out.add(w.glow(p_, col, 0.55, strength=1.4 * a),
                            Line(k((x, w.Y_FLOOR, w.W)), k((x, w.Y_FLOOR + w.CAR_H, w.W)), color=col,
                                 stroke_width=6).set_stroke(opacity=a))
            return out
        bot.over.append(end_glows)
        cue("are at one moment, my moment")
        self.play(ends["rear"].animate(rate_func=there_and_back).set_value(1.0),
                  ends["front"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.6)
        # what we just found (section 2), on these two trains: the end walls
        # light again, in your picture both at once, in mine the rear first
        lit = {(n, e): ValueTracker(wd.lit_fixed[i]) for n, wd in (("top", top), ("bot", bot))
               for i, e in enumerate(("rear", "front"))}
        base = {k_: v.get_value() for k_, v in lit.items()}

        def relight(dt):
            for n, wd in (("top", top), ("bot", bot)):
                wd.lit_fixed = (lit[(n, "rear")].get_value(), lit[(n, "front")].get_value())
        self.add_updater(relight)
        cue("And we just found that your moments and mine are not the same")
        self.play(*[v.animate.set_value(0.03) for v in lit.values()], run_time=0.4)
        self.play(lit[("top", "rear")].animate.set_value(1.0), lit[("top", "front")].animate.set_value(1.0),
                  run_time=0.35)
        self.wait(0.3)
        self.play(lit[("bot", "rear")].animate.set_value(1.0), run_time=0.35)
        self.wait(0.45)
        self.play(lit[("bot", "front")].animate.set_value(1.0), run_time=0.35)
        self.play(*[v.animate.set_value(base[k_]) for k_, v in lit.items()],
                  run_time=max(0.3, min(0.7, cue.left("my picture shows your front and your rear") - 0.05)))
        self.remove_updater(relight)
        cue("my picture shows your front and your rear at two different moments")
        ends_col.set_value(1.0)
        self.play(ends["rear"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.3)
        self.play(ends["front"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.3)
        bot.over.remove(end_glows)
        cue("We just drew them that way")
        self.play(P.len_w["top"].animate.set_value(1.0),
                  P.len_on.animate(rate_func=there_and_back).set_value(0.4), run_time=1.0)
        cue("And the same goes for my track")
        self.play(P.len_on.animate.set_value(0.0), run_time=0.6)
        cue("In your picture it moves past")
        self.play(top.track_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        cue("So let's see whether some lengths can make our marks agree")
        self.play(P.glow.animate(rate_func=there_and_back).set_value(0.8), run_time=1.0)
        # what needs nobody's moment: your train in your picture (and my track, next)
        cue("The ones at rest need nobody's moment")
        P.len_w["bot"].set_value(0.0)
        P.len_w["top"].set_value(1.0)
        self.play(P.len_on.animate.set_value(1.0), run_time=0.6)
        self.play(P.len_on.animate.set_value(0.0), run_time=0.6)
        P.len_w["bot"].set_value(1.0)

        # the lengths at rest are kept: L' on your train, my track as it is
        cue("Your train, measured by you, we call L′")
        lp_a = ValueTracker(0.0)
        lp0 = MathTex("L'", color=ACCENT).scale(0.8)

        def l_prime():                     # spanned over the roof, as L is
            a = lp_a.get_value()
            if a < 0.01:
                return VGroup()
            k, y = top.cam(), w.Y_FLOOR + w.CAR_H + 0.22
            pa, pb = k((P.uF_t - top.L.get_value(), y, w.W)), k((P.uF_t, y, w.W))
            sp = VGroup(Line(pa, pb, color=ACCENT, stroke_width=3),
                        *[Line(e + DOWN * 0.12, e + UP * 0.12, color=ACCENT, stroke_width=3)
                          for e in (pa, pb)])
            return _fade(VGroup(sp, lp0.copy().next_to(sp, RIGHT, 0.15)), a)
        self.add(always_redraw(l_prime))
        self.play(lp_a.animate.set_value(1.0), run_time=0.6)
        cue("and my track, measured by me, stays unprimed")
        self.play(bot.track_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        # the moving ones change: the train in my picture, the track in yours
        cue("What we are free to change are the moving ones")
        P.len_w["top"].set_value(0.0)
        self.play(P.len_on.animate.set_value(1.0), run_time=0.6)
        cue("and the track in yours")
        self.play(top.track_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        cue("since we are in the same situation")
        self.play(P.len_on.animate(rate_func=there_and_back).set_value(0.4),
                  top.track_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.3)
        cue("So let's shorten both of them")
        self.play(P.len_on.animate.set_value(0.0), lp_a.animate.set_value(0.0), run_time=0.6)
        P.len_w["top"].set_value(1.0)

        # one factor on both moving things, turned from the first words to
        # where they agree: each picture also shows the other's marks
        cue("Watch the rear marks as we turn the factor up")
        self.play(P.blue_top.animate.set_value(1.0), P.orange_bot.animate.set_value(1.0),
                  run_time=0.6)
        t_a = self.time
        t_b = cue.peek("At one value, the marks agree") + 0.3
        t_agree = cue.schedule("At one value, the marks agree")

        def turn(dt):
            x = float(np.clip((self.time - t_a) / max(t_b - t_a, 1.0), 0.0, 1.0))
            f = 1.0 - 0.2 * smooth(x)
            P.f_tr.set_value(f)
            P.s_top.set_value(f)
            y = (self.time - t_agree) / 1.2
            P.glow.set_value(math.sin(math.pi * y) if 0.0 <= y <= 1.0 else 0.0)
        self.add_updater(turn)
        cue("In your picture, your marks stay")
        self.play(P.glow_w["top"].animate(rate_func=there_and_back).set_value(0.9), run_time=1.0)
        cue("and only mine move, along with the track")
        self.play(top.track_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        cue("In my picture, both move toward each other")
        self.play(P.glow_w["bot"].animate(rate_func=there_and_back).set_value(0.9), run_time=1.0)
        cue("At one value, the marks agree")
        (lambda d_: self.wait(d_) if d_ > 0.04 else None)(t_b + 1.0 - self.time)
        self.remove_updater(turn)
        P.glow.set_value(0.0)
        cue("That factor we call gamma")
        self.play(P.merge.animate.set_value(1.0),
                  P.glow.animate(rate_func=there_and_back).set_value(1.2), run_time=1.2)

        # the same story: every mark white, the same division under each
        cue("On screen though, they still sit")
        self.play(P.allwhite.animate.set_value(1.0), run_time=1.2)
        cue("But count the divisions of the track")
        self.play(P.num_on.animate.set_value(1.0), run_time=0.8)
        cue("Each mark sits on the same division")
        self.play(P.num_hi.animate.set_value(1.0), run_time=0.8)


        # one picture, the observer turned from the track to the train and back:
        # the train grows to its own length, the track's divisions and its marks
        # close in, and the marks end on the train's walls
        cue("So here is what we found")
        CY_ONE = -0.6

        def obs_readout():
            u = P.obs.get_value()
            col = interpolate_color(ManimColor(SECOND), ManimColor(ACCENT), u / V * C)
            g = VGroup(MathTex("u", "=", color=col).scale(0.75),
                       DecimalNumber(u, num_decimal_places=2, color=col).scale(0.75),
                       MathTex("c", color=col).scale(0.75)).arrange(RIGHT, buff=0.1)
            return g.next_to(bot.badge_xy, RIGHT, 0.45)
        self.play(top.alpha.animate.set_value(0.0), P.cy_b.animate.set_value(CY_ONE),
                  P.badge_up.animate.set_value(1.0), P.blue_top.animate.set_value(0.0),
                  P.orange_bot.animate.set_value(0.0), run_time=1.2, rate_func=smooth)
        # built after the move: FadeIn freezes an always_redraw where it was made
        ro = always_redraw(obs_readout)
        self.play(FadeIn(ro), run_time=0.4)
        self.play(P.obs.animate.set_value(V / C),
                  run_time=max(1.5, cue.left("This is called length contraction") - 0.1),
                  rate_func=smooth)
        cue("This is called length contraction")
        # the key term as it is named, where S1Why named its own
        term = MathTex(r"\text{length contraction}", color=FG).scale(0.85).move_to(UP * 3.2)
        self.play(FadeIn(term, shift=DOWN * 0.1), run_time=0.6)
        self.play(P.obs.animate.set_value(0.0),
                  run_time=max(1.5, cue.left("And notice what it took to find it") - 0.7), rate_func=smooth)
        cue("And notice what it took to find it")
        # the term and readout gone in the first third, before your picture
        # comes in under them (the half-faded term sat under the train)
        early = lambda t: smooth(min(1.0, 3.0 * t))
        self.play(FadeOut(ro, rate_func=early), FadeOut(term, rate_func=early),
                  # (smooth per animation: a play-level rate_func overrides the fades')
                  top.alpha.animate(rate_func=smooth).set_value(1.0),
                  P.cy_b.animate(rate_func=smooth).set_value(BOT_Y),
                  P.badge_up.animate(rate_func=smooth).set_value(0.0), run_time=1.2)
        # what it took, on the picture (14 s of still panes):
        # the marks, then the moving train's length, the thing we assumed shared
        cue("and the fact that a mark is a mark")
        self.play(top.mark_glow.animate(rate_func=there_and_back).set_value(1.0),
                  bot.mark_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        cue("the length of a moving thing")
        P.len_w["top"].set_value(0.0)          # the moving train only: mine
        self.play(P.len_on.animate(rate_func=there_and_back).set_value(1.0), run_time=1.6)
        P.len_w["top"].set_value(1.0)
        cue.until("And how big is gamma?")
        save_state("S2LengthsTop", top)
        save_state("S2LengthsBottom", bot)


def _eq(*parts, primed=(), unprimed=(), scale=0.75):
    """MathTex from parts; the train's (primed) quantities coral, the
    track's (unprimed) blue, where the two are set against each other."""
    m = MathTex(*parts).scale(scale)
    for i in primed:
        m[i].set_color(ACCENT)
    for i in unprimed:
        m[i].set_color(SECOND)
    return m


class S2Gamma(ZoomScene):
    """How big gamma is: the four lengths written beside the pictures they
    come from, then the algebra beside the trains, the pictures dimmed behind
    it, ending on the box and 1 - v^2/c^2 = 1/gamma^2 under it."""

    def construct(self):
        cue = Cues(self, "And how big is gamma?")
        P = Panes(self, cue.t0)
        P.resolved()
        top, bot = P.top, P.bot
        COL = -4.25
        cue("For you, the light's two marks sit right at your walls")
        e1 = _eq("D'", "=", "L'", primed=(0, 2)).move_to([COL, TOP_Y + 1.25, 0])
        self.play(Write(e1), P.glow_w["top"].animate(rate_func=there_and_back).set_value(0.9),
                  run_time=1.0)
        # in the voice's order: my track's stretch shortened in yours,
        # then your train shortened in mine, then the light's relation
        cue("shortened by gamma, is your train's length")
        e4 = _eq("D'", "=", r"\frac{D}{\gamma}", primed=(0,)).move_to([COL, TOP_Y + 0.4, 0])
        e4[2][0].set_color(SECOND)
        self.play(Write(e4), top.track_glow.animate(rate_func=there_and_back).set_value(1.0),
                  run_time=1.0)
        cue("In my picture, your train is shortened by gamma too")
        e3 = _eq("L", "=", r"\frac{L'}{\gamma}", unprimed=(0,)).move_to([COL, BOT_Y + 0.45, 0])
        e3[2][0:2].set_color(ACCENT)
        # the train's moving length in my picture
        P.len_w["top"].set_value(0.0)
        self.play(Write(e3), P.len_on.animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        P.len_w["top"].set_value(1.0)
        cue("And our light experiment gives us a relation")
        e2 = _eq("D", "=", r"\frac{L\,c^2}{c^2 - v^2}", unprimed=(0,)).move_to([COL, BOT_Y + 1.55, 0])
        e2[2][0].set_color(SECOND)
        self.play(Write(e2), P.glow_w["bot"].animate(rate_func=there_and_back).set_value(0.9),
                  run_time=1.0)

        # the algebra, in the free column left of the trains (in the middle the
        # dimmed train's roof ran through it), the pictures dimmed behind it
        cue("Put that together")
        veil = Rectangle(width=16, height=9, stroke_width=0).set_fill(BG_DARK, 0.0)
        self.add(veil)
        a = _eq("L'", "=", r"\frac{D}{\gamma}").move_to([-3.3, 0.05, 0])
        b = _eq("D", "=", r"\frac{L'\,c^2}{\gamma\,(c^2 - v^2)}").move_to([-3.3, -1.15, 0])
        # every line held to be read; the voice pauses for the algebra
        self.play(veil.animate.set_fill(opacity=0.78), run_time=0.6)
        self.play(TransformMatchingShapes(VGroup(e1, e4), a),
                  TransformMatchingShapes(VGroup(e2, e3), b), run_time=1.2)
        self.wait(0.8)
        c_ = _eq("L'", "=", r"\frac{L'\,c^2}{\gamma^2\,(c^2 - v^2)}", scale=0.85).move_to([-3.3, -0.55, 0])
        self.play(TransformMatchingShapes(VGroup(a, b), c_), run_time=1.1)
        self.wait(0.8)
        d = _eq(r"\gamma^2", "=", r"\frac{c^2}{c^2 - v^2}", scale=0.85).move_to([-3.3, -0.55, 0])
        self.play(TransformMatchingShapes(c_, d), run_time=1.0)
        self.wait(0.8)
        box = MathTex(r"\boxed{\gamma = \frac{1}{\sqrt{1 - v^2/c^2}}}").scale(0.92).move_to([-3.3, -0.14, 0])
        cue("[result]")
        self.play(TransformMatchingShapes(d, box), run_time=0.6)
        under = MathTex(r"1 - \frac{v^2}{c^2} = \frac{1}{\gamma^2}").scale(0.7).next_to(box, DOWN, 0.1)
        self.play(FadeIn(under, shift=UP * 0.1),
                  run_time=max(0.3, min(0.7, cue.left("Notice that gamma depends only") - 0.05)))
        # the result stays while the voice speaks about it 
        # about it, its v over c lit on its words
        cue("Notice that gamma depends only")
        cue("how fast the train moves")
        self.play(box.animate(rate_func=there_and_back).scale(1.05),
                  under[0][2:7].animate(rate_func=there_and_back).set_color(SECOND), run_time=1.4)
        hold = cue.left("Speed it up, and the train gets shorter") - 1.0
        if hold > 0.05:
            self.wait(hold)
        self.play(FadeOut(box), FadeOut(under), veil.animate.set_fill(opacity=0.0), run_time=0.9)
        self.remove(veil)

        # gamma against the speed, on the pictures themselves: both factors
        # follow v (the marks with them, D = L c^2/(c^2 - v^2)), so the train
        # shrinks in the track's picture as v goes up and has its full length
        # at rest
        def g_readout():
            b = P.beta.get_value()
            v_ = VGroup(MathTex("v", "=").scale(0.75),
                        DecimalNumber(b, num_decimal_places=2).scale(0.75),
                        MathTex("c").scale(0.75)).arrange(RIGHT, buff=0.12)
            g_ = VGroup(MathTex(r"\gamma", "=").scale(0.75),
                        DecimalNumber(1 / math.sqrt(1 - b * b), num_decimal_places=2)
                        .scale(0.75)).arrange(RIGHT, buff=0.12)
            return VGroup(v_, g_).arrange(DOWN, aligned_edge=LEFT, buff=0.2) \
                .move_to([-4.6, BOT_Y + 1.25, 0])
        ro = always_redraw(g_readout)

        def follow(dt):
            f = math.sqrt(1 - P.beta.get_value() ** 2)
            P.f_tr.set_value(f)
            P.s_top.set_value(f)
        cue("Speed it up, and the train gets shorter")
        self.play(FadeIn(ro), run_time=0.5)
        self.add_updater(follow)
        self.play(P.beta.animate.set_value(0.9), run_time=2.4, rate_func=smooth)
        cue("Slow it down, and there is almost no difference")
        self.play(P.beta.animate.set_value(0.08),
                  run_time=max(1.0, min(2.6, cue.left("You might also ask about the other direction") - 1.35)), rate_func=smooth)
        # hand-off: back to 0.6 c; the side note cuts to the stage
        cue.until("You might also ask about the other direction", before=1.3)
        self.play(P.beta.animate.set_value(0.6), FadeOut(ro), run_time=1.2, rate_func=smooth)
        self.remove_updater(follow)
        cue.until("You might also ask about the other direction")


POLE_X = 1.2                      # the pole, on the platform's near edge
POLE_Z = w.PLAT_Z0 + 0.25
ROOF_Y = w.Y_FLOOR + w.CAR_H      # the train's roof (at rest and moving: across the motion)


class S2Pole(ZoomScene):
    """Across the motion, and positions in general
    (x' = gamma (x - v t)). A cut to the stage:
    the track's picture, the train at 0.6 c (4.8 long for the track).

      "You might also ask about the other direction"        a pole on the platform's edge, as tall as the
                             train at rest; the train passes and its roof
                             leaves a mark exactly at the pole's top
      "Now, how does..."     the train again, the rear mark on the track; an
                             event inside the train; the world stops; the
                             spans x and v t from the rear mark, then x - v t
                             from the train's rear to the event
      "[result]"             x' = gamma (x - v t) in the band

    Rejected: the two panes of S2Gamma, which show only lengths along the
    track and no time; a single moment of the track's picture says the
    same with less on screen. Labels are held to the world."""

    def construct(self):
        cue = Cues(self, "You might also ask about the other direction")
        t_pass = cue.peek("If the height changed with the motion") - 0.7     # the roof at the pole
        L = 6.0 / G
        x0 = POLE_X + 0.35 - L / 2 - V * t_pass                          # the front reaches it then
        # opens at an earlier observer's place, with the train in the picture ("the
        # train's height"), and hops on to the pole
        wd = World(self, L=L, x=x0, cam_x=x0 + V * 3.0, spd=V, obs=(), zoom=1.2)
        wd.lamp_on.set_value(0.0)
        # we stand with a track observer (the camera is an observer's eyes);
        # no figures from section 2 on: the corner badge says whose
        wd.obs = [POLE_X - 1.0 + OBS_D * k for k in range(-3, 4)]
        wd.me_tr.set_value(1.0)
        pole_a = ValueTracker(0.0)
        mark_a = ValueTracker(0.0)
        mark_g = ValueTracker(0.0)
        h = ROOF_Y - w.Y_PLAT

        def pole(k):
            a = pole_a.get_value()
            if a < 0.01:
                return VGroup()
            out = VGroup(w.seg(k, (POLE_X, w.Y_PLAT, POLE_Z), (POLE_X, ROOF_Y, POLE_Z), FG, 4, 0.8 * a))
            if mark_a.get_value() > 0.01:
                m = mark_a.get_value()
                g = mark_g.get_value()
                out.add(w.seg(k, (POLE_X - 0.28, ROOF_Y, POLE_Z), (POLE_X + 0.28, ROOF_Y, POLE_Z),
                              FG, 5 + 6 * g, m))
            return out
        wd.over.append(pole)
        made = []

        def roof_mark(dt):               # the roof's front edge passes the pole's top
            if not made and wd.X.get_value() + L / 2 >= POLE_X:
                made.append(self.time)
                mark_a.set_value(1.0)
        self.add_updater(roof_mark)
        cue("Put a pole next to the track")
        # seen so that below and above the top are clear: the eye at the roof's height,
        # turned a little toward the oncoming train: the roof is edge-on, one
        # line, so a mark below the top or a roof passing above reads at once
        home = {n: getattr(wd, n).get_value() for n in ("elev", "ty", "cy", "yaw", "zoom")}
        self.play(pole_a.animate.set_value(1.0), wd.elev.animate.set_value(0.0),
                  wd.ty.animate.set_value(ROOF_Y), wd.cy.animate.set_value(0.6),
                  wd.yaw.animate.set_value(-22.0), wd.zoom.animate.set_value(1.35),
                  wd.camg.animate.set_value(POLE_X - 0.4),
                  run_time=1.8, rate_func=smooth)

        # the two "what ifs" on the pole itself : a roof passing lower leaves a lower mark, one
        # passing higher none, its line clear above the top; both go when
        # the voice turns to what we must agree on
        lo_a, hi_a = ValueTracker(0.0), ValueTracker(0.0)
        DH = 0.42

        def what_if(k):
            out = VGroup()
            lo, hi = lo_a.get_value(), hi_a.get_value()
            if lo > 0.01:      # a mark lower down
                out.add(w.seg(k, (POLE_X - 0.28, ROOF_Y - DH, POLE_Z), (POLE_X + 0.28, ROOF_Y - DH, POLE_Z),
                              FG, 4, 0.45 * lo))   # faint: a mark that is not there
            if hi > 0.01:      # the roof's line passing above: no mark
                a, b = k((POLE_X - 1.1, ROOF_Y + DH, POLE_Z)), k((POLE_X + 1.1, ROOF_Y + DH, POLE_Z))
                out.add(DashedLine(a, b, color=FG, stroke_width=2.5, dash_length=0.12)
                        .set_stroke(opacity=0.45 * hi))
            return out
        wd.over.append(what_if)
        cue("mark the pole lower down")
        self.play(lo_a.animate.set_value(1.0), run_time=0.6)
        cue("pass above and leave no mark at all")
        self.play(hi_a.animate.set_value(1.0), run_time=0.6)
        cue("whether there is a mark at all")
        self.play(lo_a.animate.set_value(0.0), hi_a.animate.set_value(0.0), run_time=0.8)
        wd.over.remove(what_if)
        cue("So the mark sits exactly at the top")
        self.play(mark_g.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        self.remove_updater(roof_mark)

        # --- positions in general ------------------------------------------
        cue("So far, we compared whole lengths")
        t_ev = cue.peek("Say it happens at a place x") + 0.05   # lit on "happens", the span on "at a place x"
        run_up = 2.6                                  # the rear passes the mark this long before
        x_m = POLE_X - 4.6                            # the rear mark: x = 0
        x_back = x_m + L / 2 - V * (t_ev - run_up - (self.time + 1.6))
        # the track's people dimmed while we measure (they stood over the spans)
        self.play(pole_a.animate.set_value(0.0), wd.obs_alpha.animate.set_value(0.3),
                  *[getattr(wd, n).animate.set_value(v) for n, v in home.items()],
                  run_time=1.0, rate_func=smooth)
        wd.over.remove(pole)
        wd.rewind(X=x_back, run_time=1.6)
        m_on = ValueTracker(1.0)                      # the rear mark (faded at the train's picture)
        wd.under.append(lambda k: _fade(w.track_mark(k, x_m), m_on.get_value())
                        if m_on.get_value() > 0.01 else VGroup())
        self.play(wd.spd.animate.set_value(V), run_time=0.3, rate_func=rate_functions.ease_in_sine)
        (lambda d_: self.wait(d_) if d_ > 0.04 else None)(t_ev - self.time)
        x_rear = wd.X.get_value() - L / 2
        x_e = x_rear + 3.3                            # inside the train
        ev = ValueTracker(0.0)
        stretch = ValueTracker(1.0)                   # 1: the track's picture, G: the train's

        def event(k):
            """Something happening inside the train (on its near wall, half way up),
            with a faint line down to the track, where x is measured. Rejected: on
            the track bed, where it and its t sat among the wheels."""
            a = ev.get_value()
            if a < 0.01:
                return VGroup()
            xe = x_rear_now() + (x_e - x_rear) * stretch.get_value()
            at = k((xe, w.Y_MID, w.W))
            foot = k((xe, w.Y_TRACK - 0.3, w.W))
            return VGroup(DashedLine(at, foot, color=FG, stroke_width=2, dash_length=0.07)
                          .set_stroke(opacity=0.45 * min(1.0, a)),
                          w.glow(at, FG, r=0.35 * a, strength=a),
                          Dot(at, radius=0.08, color=FG).set_opacity(min(1.0, a)))
        x_rear_now = lambda: wd.X.get_value() - wd.L.get_value() / 2
        wd.over.append(event)
        # stopped: the train's velocity as its arrow (an arrow in
        # still frames), through x, v t and x - v t; in with the stop, so
        # "at a place x" stays on its word
        wd.v_len.set_value(3.0 * V / C)
        self.play(ev.animate.set_value(1.0), wd.spd.animate.set_value(0.0),
                  wd.v_on.animate.set_value(1.0), run_time=0.4)
        x_rear = wd.X.get_value() - L / 2             # where the rear stopped: v t from the mark
        x_e = x_rear + 3.3

        spans = {}                                     # name -> tracker; drawn below the track

        def span(name, xa, xb, lane, colour, tex):
            a_, g_ = ValueTracker(0.0), ValueTracker(0.0)
            spans[name], spans[name + "_g"] = a_, g_
            lab = MathTex(tex, color=colour).scale(0.75)

            def draw(k):
                a = a_.get_value()
                if a < 0.01:
                    return VGroup()
                y = w.Y_TRACK - 0.42 - 0.62 * lane
                pa, pb = k((xa, y, w.W)), k((xa + (xb - xa) * min(1.0, a), y, w.W))
                out = VGroup(Line(pa, pb, color=colour, stroke_width=5 + 7 * g_.get_value()),
                             Line(pa + UP * 0.1, pa + DOWN * 0.1, color=colour, stroke_width=4))
                if a > 0.99:
                    out.add(Line(pb + UP * 0.1, pb + DOWN * 0.1, color=colour, stroke_width=4))
                    out.add(lab.copy().next_to((pa + pb) / 2, DOWN, buff=0.12))
                return out
            wd.over.append(draw)
            return a_
        cue("at a place x along the track")
        self.play(span("x", x_m, x_e, 0, SECOND, "x").animate.set_value(1.0), run_time=0.9)
        cue("at the time t")
        t_lab = MathTex("t", color=SECOND).scale(0.75)
        t_on = ValueTracker(0.0)
        wd.over.append(lambda k: t_lab.copy().next_to(k((x_e, w.Y_MID, w.W)), RIGHT, 0.28)   # clear of the window
                       .set_opacity(t_on.get_value()) if t_on.get_value() > 0.01 else VGroup())
        self.play(t_on.animate.set_value(1.0), run_time=0.5)
        cue("both counted from the rear mark")
        self.play(wd.mark_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        cue("By then, the train's rear has moved on to v t")
        self.play(span("vt", x_m, x_rear, 1, SECOND, "v\\,t").animate.set_value(1.0), run_time=0.9)
        cue("the event is x minus v t in front of the rear wall")
        self.play(span("rest", x_rear, x_e, 1, FG, "x - v\\,t").animate.set_value(1.0), run_time=0.9)
        cue("And that stretch is a piece of the moving train")
        self.play(spans["rest_g"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        cue("it is gamma times longer")    # on its words
        eq = MathTex("x'", "=", r"\gamma", r"\,(x - v\,t)").scale(0.95).move_to(UP * 2.75)
        eq[0].set_color(ACCENT)
        self.play(Write(eq), run_time=1.2)
        # (show it for each of them) the same moment in
        # the train's picture: we step onto the train, which takes its own
        # length (gamma longer), the track's divisions close in, and the
        # stretch from the rear to the event becomes x'. The track's spans
        # and its mark go first: where the mark is at the train's "now" is
        # not the stretched v t (that needs the clocks)
        cue("In your picture, that stretch takes its full length again")
        self.play(*[spans[n].animate.set_value(0.0) for n in ("x", "vt")], t_on.animate.set_value(0.0),
                  m_on.animate.set_value(0.0), wd.v_on.animate.set_value(0.0), run_time=0.6)
        xp_lab = MathTex("x'", color=ACCENT).scale(0.75)
        xv_lab = MathTex("x - v\\,t", color=FG).scale(0.75)
        xp_on = ValueTracker(0.0)

        def x_prime(k):
            a = xp_on.get_value()
            if a < 0.01:
                return VGroup()
            y = w.Y_TRACK - 0.42 - 0.62
            xa = x_rear_now()
            pa = k((xa, y, w.W))
            pb = k((xa + (x_e - x_rear) * stretch.get_value(), y, w.W))
            u = (stretch.get_value() - 1) / (G - 1)
            col = interpolate_color(ManimColor(FG), ManimColor(ACCENT), u)
            out = VGroup(Line(pa, pb, color=col, stroke_width=5),
                         *[Line(e + UP * 0.1, e + DOWN * 0.1, color=col, stroke_width=4) for e in (pa, pb)])
            lab = xp_lab if u > 0.5 else xv_lab
            out.add(lab.copy().next_to((pa + pb) / 2, DOWN, 0.12).set_opacity(abs(2 * u - 1)))
            return out
        wd.over.append(x_prime)
        spans["rest"].set_value(0.0)          # the same span, now drawn by x_prime
        xp_on.set_value(1.0)
        xr0 = x_rear
        self.play(stretch.animate.set_value(G), wd.L.animate.set_value(L * G),
                  wd.X.animate.set_value(xr0 + L * G / 2),
                  wd.spacing.animate.set_value(w.SLEEPER / G),
                  wd.camg.animate.set_value(xr0 + L * G / 2), wd.who.animate.set_value(1.0),
                  wd.me_tr.animate.set_value(0.0), wd.me_tn.animate.set_value(1.0),
                  run_time=2.4, rate_func=smooth)
        cue("That is x′, where the event happens for you")
        # yours is a still too: the track's velocity
        self.play(wd.tv_on.animate.set_value(1.0), run_time=0.4)
        self.wait(0.6)
        # what the lengths do for the light: its arrivals on
        # the same spots for both of us
        cue("its arrivals at the walls sit at the same spots for both of us")
        self.play(wd.mark_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        # "while each of us still sees it as a perfect sphere" (10 s
        # still here): the construction goes, the lamp flashes in your picture,
        # its sphere reaching both walls at once, at the marks
        cue("while each of us still sees it as a perfect sphere")
        self.play(FadeOut(eq), xp_on.animate.set_value(0.0), ev.animate.set_value(0.0),
                  wd.tv_on.animate.set_value(0.0), wd.lamp_on.animate.set_value(1.0), run_time=0.8)
        wd.sphere.set_value(1.0)
        wd.start_flash("train", pre=0.2)
        h = wd.L.get_value() / 2
        self.play(wd.A.animate.set_value(h / C + 0.2),
                  run_time=max(1.5, min(3.2, cue.left("That leaves when things happen") - 0.2)),
                  rate_func=linear)
        cue.until("That leaves when things happen")


BG_DARK = "#12131A"


# --- the clocks ---------------------------------------------------------------
# One clock at each end of the train (coral) and one at each mark (blue,
# hung under the track bed on a short stem), in both pictures. Numbers, in
# screen seconds (C = 1.6, v = 0.6 c, gamma = 1.25, L' = 6, L = 4.8, D = 7.5):
#   track's picture: rear wall lit at tr = 0.9375, front at tf = 3.75,
#     T = tf - tr = D v/c^2 = 2.8125; the train's rear clock then reads
#     L' v/c^2 = 2.25 = T/gamma (first drawn, wrongly, as T)
#   train's picture: both walls lit at ta = 1.875; the track's clocks read
#     0 and T there and run slow by gamma; the front mark's clock meets the
#     rear wall L'/v = 6.25 later: the train's clock reads 6.25 = L'/v, the
#     track's T + 6.25/gamma = 7.8125 = D/v
G = 1.25
TURN = 8.0                        # seconds of reading per turn of a dial
CLOCK_R = 0.3
Y_TCLOCK = w.Y_FLOOR + 1.05       # the train's clocks, on its end walls
Y_GCLOCK = w.Y_TRACK - 0.82       # the track's clocks, under the marks
TOP_YC, BOT_YC = 2.25, -1.2       # the panes, raised to make room for the clocks
S3_CY = -0.9                      # the track's picture alone, as section 3 takes it
KINDS = ("tn_rear", "tn_front", "tr_rear", "tr_front")
SIDE = dict(tn_rear=RIGHT, tn_front=LEFT, tr_rear=LEFT, tr_front=RIGHT)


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


class ClockPanes(Panes):
    """The two pictures as S2Gamma leaves them, now live: each picture's
    flash clock (its World's A) drives its train, its marks, its light and
    its four clocks, so a replay is just A run again."""

    def __init__(self, scene, t0, settled=False):
        # settled: the marks as S2Gamma left them, until a picture is rewound
        self.fresh = {"top": not settled, "bot": not settled}
        super().__init__(scene, t0)
        self.resolved()
        top, bot = self.top, self.bot
        self.free = True
        self._still = 0.0                 # live: no velocity arrow, not even on the first frame
        Lb = self.lengths()[0]
        h = Lb / 2
        tf = h / (C - V)
        bot.flash = dict(mode="track", fx=self.uF_b - h - V * tf, vf=V)
        ta = 3.0 / C
        top.flash = dict(mode="train", fx=self.uF_t - 3.0 - V * ta, vf=V, lock=True)
        top.gain.set_value(1.0)
        top.A.set_value(ta + 0.035)       # as section 1 left the light
        bot.A.set_value(tf + 0.03)
        for wd in (top, bot):
            wd.lit_fixed = None
            wd.arate.set_value(0.0)
            wd.A_stop = None
            wd.X.set_value(wd.flash["fx"] + V * wd.A.get_value())
        self.T = 7.5 * V / C ** 2
        self.truth = ValueTracker(0.0)    # 1: the train's clocks run slow in the track's picture
        self.clk_on = ValueTracker(0.0)
        self.paths = ValueTracker(0.0)    # the light's ways, gold on the bed (track's picture)
        self.paths_top = ValueTracker(0.0)  # the same in the train's picture
        self.path_glow = ValueTracker(0.0)
        self.arrow = ValueTracker(0.0)    # the track's motion, in the train's picture
        self.en = {(p, g): False for p in ("top", "bot") for g in ("tn", "tr")}
        self.hl = {(p, k): ValueTracker(1.0) for p in ("top", "bot") for k in KINDS}
        self.pulse = {(p, k): ValueTracker(0.0) for p in ("top", "bot") for k in KINDS}
        self.tags = {}                    # (pane, kind) -> dict(tex, old, a, mix)
        self.spans = {}                   # (pane, group) -> dict(tex, a)
        self._tex = {}
        bot.under.append(self._paths_layer(bot, self.paths))
        top.under.append(self._paths_layer(top, self.paths_top))
        for wd in (top, bot):
            wd.over.append(self._clocks_layer(wd))
        self._update(0)

    def pn(self, wd):
        return "top" if wd is self.top else "bot"

    def mark_age(self, wd, which):
        age = super().mark_age(wd, which)
        if age is None:
            return None
        if age < 0:
            self.fresh[self.pn(wd)] = True
        return age if self.fresh[self.pn(wd)] else None

    def wd(self, pn):
        return self.top if pn == "top" else self.bot

    # --- the clocks ---------------------------------------------------------
    def clock_at(self, wd, kind):
        x, L = wd.X.get_value(), wd.L.get_value()
        if kind == "tn_rear":
            return (x - L / 2, Y_TCLOCK, w.W + 0.05)
        if kind == "tn_front":
            return (x + L / 2, Y_TCLOCK, w.W + 0.05)
        uF = self.uF_t if wd is self.top else self.uF_b
        D = self.K() * self.lengths()[0] * (self.s_top.get_value() if wd is self.top else 1.0)
        return (uF if kind == "tr_front" else uF - D, Y_GCLOCK, w.W)

    def reading(self, wd, kind):
        """(reading in seconds, seconds since it was set), or None if unset."""
        p = self.pn(wd)
        if not self.en[(p, kind[:2])]:
            return None
        A = wd.A.get_value()
        tr, tf = wd.arrivals()
        if wd is self.bot:
            rate = 1.0 - self.truth.get_value() * (1.0 - 1.0 / G)
            t_set = tr if kind in ("tn_rear", "tr_rear") else tf
            if A < t_set:
                return None
            s = A - t_set
            if kind.startswith("tn"):
                return s * rate, s
            return (A - tr), s
        if A < tr:
            return None
        s = A - tr
        if kind.startswith("tn"):
            return s, s
        return (self.T if kind == "tr_front" else 0.0) + s / G, s

    def _clock(self, k, wd, kind):
        p = self.pn(wd)
        a = self.clk_on.get_value() * self.hl[(p, kind)].get_value()
        if a < 0.01:
            return VGroup()
        at = self.clock_at(wd, kind)
        col = ACCENT if kind.startswith("tn") else SECOND
        r = self.reading(wd, kind)
        out = VGroup()
        if kind.startswith("tr"):
            out.add(w.seg(k, (at[0], w.Y_TRACK - 0.36, w.W), (at[0], at[1] + CLOCK_R, w.W),
                          SECOND, 2.5, 0.6))
        if r is None:
            g = self.pulse[(p, kind)].get_value()
            if g > 0.02:
                out.add(w.glow(k(at), col, 0.75 * k.scale(at), strength=1.2 * g))
            d = w.dial(k, at, 0.0, col, r=CLOCK_R)[:-2]     # not set yet: no hand
            out.add(_fade(d, 0.4 + 0.6 * min(g, 1.0)))
        else:
            g = math.exp(-r[1] / 0.4) + self.pulse[(p, kind)].get_value()
            if g > 0.02:
                out.add(w.glow(k(at), col, 0.75 * k.scale(at), strength=1.2 * min(g, 1.5)))
            out.add(w.dial(k, at, r[0] / TURN, col, r=CLOCK_R))
        return _fade(out, a)

    def tex(self, s):
        if s not in self._tex:
            self._tex[s] = MathTex(s).scale(0.7)
        return self._tex[s]

    def _tag(self, k, wd, kind):
        t = self.tags.get((self.pn(wd), kind))
        if t is None:
            return VGroup()
        a = t["a"].get_value() * self.clk_on.get_value()
        if a < 0.01:
            return VGroup()
        at = self.clock_at(wd, kind)
        c, rr = k(at), CLOCK_R * k.scale(at)
        out = VGroup()
        mix = t["mix"].get_value()
        # one after the other: the two stand in one place
        for s, b in ((t["old"], max(0.0, 1 - 2 * mix)), (t["tex"], max(0.0, 2 * mix - 1))):
            if s is None or b * a < 0.01:
                continue
            m = self.tex(s).copy()
            side = t.get("side")
            side = SIDE[kind] if side is None else side
            # a train clock's tag outside its end wall: clear of the lit wall
            outside = (kind == "tn_front" and side is SIDE[kind]) or \
                      (kind == "tn_rear" and side is not SIDE[kind])
            buff = 0.5 if outside else 0.14
            m.move_to(c + side * (rr + buff + m.width / 2))
            out.add(m.set_opacity(a * b))
        return out

    def _span(self, k, wd, group):
        sp = self.spans.get((self.pn(wd), group))
        if sp is None or sp["a"].get_value() < 0.01:
            return VGroup()
        a = sp["a"].get_value() * self.clk_on.get_value()
        col = ACCENT if group == "tn" else SECOND
        ends = [list(self.clock_at(wd, group + s)) for s in ("_rear", "_front")]
        rr = CLOCK_R * k.scale(tuple(ends[0]))
        if group == "tn":
            # clock to clock at the clocks' height, under the windows (lower,
            # it sits on the far bogies seen through the wall)
            for e in ends:
                e[1] = Y_TCLOCK
        pa, pb = (k(tuple(e)) for e in ends)
        # the train's span is read beside the lamp's pole, not on it (the
        # pole hangs at the middle)
        mid = pa + (0.3 if group == "tn" else 0.5) * (pb - pa)
        lab = self.tex(sp["tex"]).copy().set_color(col).move_to(mid)
        gap = lab.width / 2 + 0.12
        out = VGroup(lab.set_opacity(a))
        # pieces as (from, to, direction): rear clock -> label, front clock -> label
        pieces = [(e + RIGHT * s * (rr + 0.1), mid - RIGHT * s * gap, s)
                  for e, s in ((pa, 1), (pb, -1))]
        if group == "tn":
            # broken round the lamp, which hangs half way along at this height
            lamp, lg = 0.5 * (pa + pb), 0.2 * wd.lamp_on.get_value()     # no lamp, no break
            p0, p1, s = pieces[1]
            pieces[1:] = [(p0, lamp + RIGHT * lg, s), (lamp + LEFT * lg, p1, s)]
        for p0, p1, s in pieces:
            if (p1[0] - p0[0]) * s > 0.05:
                out.add(Line(p0, p1, color=col, stroke_width=3).set_stroke(opacity=0.85 * a))
        return out

    def _clocks_layer(self, wd):
        def layer(k):
            out = VGroup()
            if self.clk_on.get_value() < 0.01:
                return out
            for g in ("tn", "tr"):
                out.add(self._span(k, wd, g))
            for kind in KINDS:
                out.add(self._clock(k, wd, kind), self._tag(k, wd, kind))
            # (show motion by moving it) the track's
            # velocity arrow in the train's picture is retired; the pictures
            # run whenever the voice speaks of the motion
            if False and wd is self.top and self.arrow.get_value() > 0.01:
                a = self.arrow.get_value()
                y = k((0, Y_GCLOCK, w.W))[1]
                ar = Arrow(RIGHT * -2.6 + UP * y, RIGHT * -4.2 + UP * y, buff=0, color=SECOND,
                           stroke_width=5, max_tip_length_to_length_ratio=0.22)
                out.add(ar.set_opacity(a),
                        MathTex("v", color=SECOND).scale(0.7).next_to(ar, UP, 0.1)
                        .set_opacity(a))
            return out
        return layer

    def _paths_layer(self, wd, on):
        def layer(k):
            a = on.get_value()
            if a < 0.01 or not wd.live():
                return VGroup()
            A = wd.A.get_value()
            tr, tf = wd.arrivals()
            g = self.path_glow.get_value()
            out = VGroup()
            for sgn, th in ((-1, tr), (1, tf)):
                if wd.flash["mode"] == "train":
                    # in the train's picture the light runs from the train's
                    # middle; once it has landed, its way stays on the track
                    # where it landed, from the lamp's spot then to the mark
                    if A >= th:
                        fx = wd.flash["fx"] + wd.flash["vf"] * th
                        x1 = fx + sgn * C * th
                    else:
                        fx = wd.X.get_value()
                        x1 = fx + sgn * C * A
                else:
                    fx = wd.flash["fx"]
                    x1 = fx + sgn * C * min(A, th)
                out.add(w.bed_segment(k, min(fx, x1), max(fx, x1), LIGHT, lane=0,
                                      width=5 + 3 * g, opacity=a))
            return out
        return layer

    # --- moves --------------------------------------------------------------
    def tag(self, pn, kind, tex, side=None):
        """Show a reading beside a clock (a fresh tag), or change it; `side`
        overrides SIDE (S2Meeting: your rear clock's tag outside the rear
        wall, clear of the L' span inside the train)."""
        t = self.tags.get((pn, kind))
        if t is None or t["a"].get_value() < 0.01:
            t = dict(tex=tex, old=None, a=ValueTracker(0.0), mix=ValueTracker(1.0), side=side)
            self.tags[(pn, kind)] = t
            return t["a"].animate.set_value(1.0)
        t["old"], t["tex"] = t["tex"], tex
        t["mix"].set_value(0.0)
        return t["mix"].animate.set_value(1.0)

    def untag(self, pn, kind):
        return self.tags[(pn, kind)]["a"].animate.set_value(0.0)

    def span(self, pn, group, tex):
        sp = dict(tex=tex, a=ValueTracker(0.0))
        self.spans[(pn, group)] = sp
        return sp["a"].animate.set_value(1.0)

    def unspan(self, pn, group):
        return self.spans[(pn, group)]["a"].animate.set_value(0.0)

    def flash_pulse(self, pn, kinds, v=1.0):
        return [self.pulse[(pn, k)].animate(rate_func=there_and_back).set_value(v)
                for k in kinds]

    def rewind(self, *wds, run_time=1.0):
        self.scene.play(*[wd.A.animate.set_value(-0.35) for wd in wds], run_time=run_time,
                        rate_func=smooth)

    def held(self, stage):
        """The state at the start of a later clock scene (the seams)."""
        top, bot = self.top, self.bot
        self.num_on.set_value(0.0)
        self.clk_on.set_value(1.0)
        self.paths.set_value(1.0)
        self.cy_t.set_value(TOP_YC)
        self.cy_b.set_value(BOT_YC)
        for wd in (top, bot):
            wd.lamp_on.set_value(1.0)
        for key in self.en:
            self.en[key] = True
        tr_b, tf_b = bot.arrivals()
        ta = top.arrivals()[0]
        bot.A.set_value(tf_b + 0.12)
        top.A.set_value(ta + 0.15)
        for wd in (top, bot):
            wd.X.set_value(wd.flash["fx"] + V * wd.A.get_value())
        # S2Clocks' camera rides with the train from A = ta + 0.035 on (the seam)
        top.camg.set_value(top.X.get_value() + 3.0 - V * 0.035 - FRONT_AT / ZOOM)

        def on(pn, kind, tex):
            self.tags[(pn, kind)] = dict(tex=tex, old=None, a=ValueTracker(1.0),
                                         mix=ValueTracker(1.0))
        if stage == "rule":
            # as S2Clocks leaves it: the train's view of the track's pair (0
            # and T), the track's pair spanned D; the train's clocks not yet
            # set in the track's picture; the light's paths gone
            self.en[("bot", "tn")] = False
            self.paths.set_value(0.0)
            for pn, kind, tex in (("top", "tr_rear", "0"), ("top", "tr_front", "T")):
                on(pn, kind, tex)
            self.spans[("bot", "tr")] = dict(tex="D", a=ValueTracker(1.0))
            self.arrow.set_value(1.0)
        elif stage == "meeting":
            self.truth.set_value(1.0)
            for pn, kind, tex in (("top", "tr_rear", "0"), ("top", "tr_front", "T")):
                on(pn, kind, tex)
            self.arrow.set_value(1.0)
        self._update(0)


class S2Clocks(ZoomScene):
    """The clocks: now for when (the flash
    replayed, the light's paths); four clocks; each pair set by its owner,
    the train's both at zero in its picture, the track's at 0 and T in its
    picture; then the train's view of the track's pair: 0 and T at its two
    walls, out of step by T = D v/c^2, with D, not the shorter distance."""

    def construct(self):
        cue = Cues(self, "That leaves when things happen")
        P = ClockPanes(self, cue.t0, settled=True)
        top, bot = P.top, P.bot
        tr_b, tf_b = bot.arrivals()
        ta = top.arrivals()[0]

        # now for when: room for the clocks; the track's picture replayed
        self.wait(0.05)
        self.play(P.num_on.animate.set_value(0.0), P.cy_t.animate.set_value(TOP_YC),
                  P.cy_b.animate.set_value(BOT_YC), bot.lamp_on.animate.set_value(1.0),
                  top.lamp_on.animate.set_value(1.0), run_time=1.2, rate_func=smooth)
        P.rewind(top, bot, run_time=0.8)
        P.paths.set_value(1.0)
        P.paths_top.set_value(1.0)
        # both pictures replayed together: in the train's, the light covers
        # one train length; in the track's, the longer D
        same = lambda dt: top.A.set_value(min(bot.A.get_value(), ta + 0.5))
        self.add_updater(same)
        drive(self, bot.A, [(max(1.5, cue.peek("Which means it cannot") - self.time - 0.3),
                             tf_b + 0.5)])
        self.remove_updater(same)
        cue("Which means it cannot")
        self.play(P.path_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.4)

        # the four clocks
        cue("we need clocks")
        self.play(P.clk_on.animate.set_value(1.0), run_time=0.9)
        ask = ValueTracker(0.0)            # the corner observers asking (speakers.badge_ask)
        self.add(speakers.badge_ask(top, ACCENT, ask), speakers.badge_ask(bot, SECOND, ask))
        cue("We put one at each end of the train")
        self.play(*P.flash_pulse("top", ("tn_rear", "tn_front")),
                  *P.flash_pulse("bot", ("tn_rear", "tn_front")), run_time=1.1)
        cue("and one at each of my marks")
        self.play(*P.flash_pulse("top", ("tr_rear", "tr_front")),
                  *P.flash_pulse("bot", ("tr_rear", "tr_front")), run_time=1.1)
        cue("A clock's reading at an event works just like a mark")
        self.play(*P.flash_pulse("bot", ("tn_front", "tr_front")), run_time=1.2)
        # each owner's pair in the owner's own picture
        cue("Each of us sets our own pair")
        self.play(*P.flash_pulse("top", ("tn_rear", "tn_front")), run_time=1.0)
        self.play(*P.flash_pulse("bot", ("tr_rear", "tr_front")), run_time=1.0)
        cue("the same moment\" is tricky")
        self.play(ask.animate.set_value(1.0), run_time=0.5)
        cue("so we let the flash help us")
        self.play(ask.animate.set_value(0.0), run_time=0.4)
        self.play(P.paths.animate.set_value(0.0), P.paths_top.animate.set_value(0.0), run_time=0.4)
        P.rewind(top, bot, run_time=1.2)

        # each pair by its owner: the train's, in its own picture, at once
        cue("For you, the light reaches both walls at once, so it sets")
        self.play(*[P.hl[(p, k)].animate.set_value(0.45) for p in ("top", "bot")
                    for k in ("tr_rear", "tr_front")], run_time=0.5)
        P.en[("top", "tn")] = True
        z = cue.peek("so it sets both your clocks to zero") - self.time
        drive(self, top.A, [(max(1.2, z + 0.3), ta), (max(1.2, z + 0.3) + 0.9, ta + 0.15)])
        self.play(P.tag("top", "tn_rear", "0"), P.tag("top", "tn_front", "0"), run_time=0.5)

        # the track's, in its picture: 0 at the rear mark, T at the front
        cue("I set my rear one to zero")
        self.play(*[P.hl[("bot", k)].animate.set_value(1.0) for k in ("tr_rear", "tr_front")],
                  *[P.hl[("bot", k)].animate.set_value(0.45) for k in ("tn_rear", "tn_front")],
                  run_time=0.5)
        P.en[("bot", "tr")] = True
        z = cue.peek("to zero as the light gets there") - self.time
        drive(self, bot.A, [(max(1.0, z + 0.3), tr_b + 0.04)])
        self.play(P.tag("bot", "tr_rear", "0"), run_time=0.4)
        z = cue.peek("and my front one to T") - self.time
        drive(self, bot.A, [(max(1.4, z + 0.5), tf_b + 0.04), (max(1.4, z + 0.5) + 0.6, tf_b + 0.12)])
        self.play(P.tag("bot", "tr_front", "T"), run_time=0.4)

        # each pair in step for its owner; how does the other see it?
        cue("So each pair is in step, for its owner")
        self.play(*P.flash_pulse("top", ("tn_rear", "tn_front")), run_time=1.0)
        self.play(*P.flash_pulse("bot", ("tr_rear", "tr_front")), run_time=1.0)
        cue("But how does the other one see it?")
        self.play(ask.animate.set_value(1.0), run_time=0.5)
        # each pair, seen by the other: the train's view of the track's clocks
        cue("Start with your view of my clocks")
        self.play(ask.animate.set_value(0.0), run_time=0.4)
        self.play(P.untag("top", "tn_rear"), P.untag("top", "tn_front"),
                  P.untag("bot", "tr_rear"), P.untag("bot", "tr_front"),
                  *[P.hl[(p, k)].animate.set_value(1.0) for p in ("top", "bot") for k in KINDS],
                  run_time=0.6)
        P.rewind(top, run_time=1.0)
        P.en[("top", "tr")] = True
        z = cue.peek("my two clocks are sitting right at your walls") - self.time
        drive(self, top.A, [(max(1.0, z), ta), (max(1.0, z) + 1.0, ta + 0.15)])
        cue("one showing zero and the other showing T")
        self.play(P.tag("top", "tr_rear", "0"), P.tag("top", "tr_front", "T"),
                  P.arrow.animate.set_value(1.0), run_time=0.6)
        cue("So for you, my clocks are out of step")
        self.play(*P.flash_pulse("top", ("tr_rear", "tr_front")), run_time=1.0)
        # the surprise: your guess from the distance you see,
        # L', lit on its words; then D, the distance I set them apart, beside it
        cue("For you, my clocks are only L′ apart")
        self.play(P.span("top", "tn", "L'"), run_time=0.7)
        cue("you would guess L′ v over c squared")
        guess = MathTex(r"L'\,\frac{v}{c^2}", "?").scale(0.75).move_to([-4.6, TOP_YC + 0.55, 0])
        guess[0][0:2].set_color(ACCENT)
        self.play(Write(guess), run_time=0.9)
        cue("Instead, it comes out as D v over c squared")
        r1 = rule_text()
        self.play(Write(r1), guess.animate.set_opacity(0.4), run_time=0.9)
        cue("with D the distance I set my clocks apart")
        self.play(P.span("bot", "tr", "D"), run_time=0.7)
        cue("Could we have read them wrong?")
        self.play(ask.animate.set_value(1.0), run_time=0.5)
        cue("Each reading is taken right at the arrival where I set that clock")
        self.play(ask.animate.set_value(0.0), *P.flash_pulse("top", ("tr_rear", "tr_front")), run_time=1.0)
        cue("It is as if the delay belongs to whoever set the clocks")
        self.play(*P.flash_pulse("bot", ("tr_rear", "tr_front")), run_time=1.2)
        cue("something about moving clocks is not quite what we assumed")
        self.play(*P.flash_pulse("top", ("tr_rear", "tr_front")), FadeOut(guess),
                  P.unspan("top", "tn"), run_time=1.2)
        cue.until("Next, my view of your clocks")


def rule_text():
    r1 = MathTex(r"D\,\frac{v}{c^2} = T").scale(0.75).move_to([-5.0, BOT_YC + 0.2, 0])
    r1[0][0].set_color(SECOND)
    return r1


class S2Rule(ZoomScene):
    """The track's view of the train's clocks: the rear clock can no longer be read at a mark ("?");
    no guess, the rule from my clocks is applied at once (we are in the same
    situation, so it holds for both): each pair is out of step by its owner's distance
    times v/c^2, D for mine, L' for yours, T' = L' v/c^2. In the track's
    picture: the rear clock set to zero, running slow; the front set to zero
    T later, the rear one at T' = T/gamma. The voice says L' for your pair's
    distance, so the labels do. Rejected: guessing T first."""

    def construct(self):
        cue = Cues(self, "Next, my view of your clocks")
        P = ClockPanes(self, cue.t0)
        P.held("rule")
        top, bot = P.top, P.bot
        tr_b, tf_b = bot.arrivals()
        r1 = rule_text()
        self.add(r1)
        ask = ValueTracker(0.0)            # my question, at my picture's corner
        self.add(speakers.badge_ask(bot, SECOND, ask))
        self.play(ask.animate.set_value(1.0), *P.flash_pulse("bot", ("tn_rear", "tn_front")),
                  run_time=min(1.2, cue.left("Take the moment your front clock is set") - 0.05))

        # we cannot read the gap off: when the front clock is set, the rear
        # one is at no mark
        cue("Take the moment your front clock is set")
        self.play(ask.animate.set_value(0.0), run_time=0.3)
        P.rewind(bot, run_time=1.0)
        P.en[("bot", "tn")] = True
        z = cue.peek("with none of my clocks next to it") - self.time
        drive(self, bot.A, [(max(1.2, z + 0.6), tf_b + 0.04)])
        self.play(P.tag("bot", "tn_rear", "?"), run_time=0.5)

        # the rule from my clocks, applied to yours: each pair its own distance
        cue("whatever rule holds for my clocks has to hold for yours")
        self.play(*P.flash_pulse("bot", ("tr_rear", "tr_front")), run_time=1.0)
        cue("For your pair, that means the distance you set them apart")
        self.play(P.span("bot", "tr", "D"), run_time=0.7)
        cue("so yours are out of step by L′")
        self.play(P.span("top", "tn", "L'"), run_time=0.7)
        r2 = MathTex(r"L'\,\frac{v}{c^2}").scale(0.75).move_to([-4.3, TOP_YC + 0.55, 0])
        r2[0][0:2].set_color(ACCENT)
        self.play(Write(r2), run_time=0.9)
        cue("Let's call that T′")
        r2b = MathTex(r"L'\,\frac{v}{c^2} = T'").scale(0.75).move_to([-4.0, TOP_YC + 0.55, 0])
        r2b[0][0:2].set_color(ACCENT)
        self.play(TransformMatchingShapes(r2, r2b), run_time=0.8)

        # in the track's picture: the rear clock set first, running slow
        cue("Watch what that means in my picture")
        self.play(FadeOut(r1), FadeOut(r2b), P.unspan("bot", "tr"), P.unspan("top", "tn"),
                  P.untag("bot", "tn_rear"), run_time=0.6)
        P.truth.set_value(1.0)
        P.rewind(bot, run_time=0.8)
        z = cue.peek("the rear one shows T′") - self.time
        drive(self, bot.A, [(max(1.6, z), tf_b + 0.04), (max(1.6, z) + 0.5, tf_b + 0.12)])
        self.play(P.tag("bot", "tn_front", "0"), P.tag("bot", "tn_rear", "T'"), run_time=0.6)
        cue("while T passes for me")
        self.play(P.tag("bot", "tr_rear", "T"), run_time=0.5)
        cue("only T′ passes on your rear clock")
        self.play(*P.flash_pulse("bot", ("tn_rear",)), run_time=1.0)

        # T' = T / gamma
        cue("And since L′ is D over gamma")
        veil = Rectangle(width=16, height=9, stroke_width=0).set_fill(BG_DARK, 0.0)
        self.add(veil)
        e1 = _eq("T", "=", r"D\,\frac{v}{c^2}", unprimed=(0,)).move_to([-3.6, 1.05, 0])
        e1[2][0].set_color(SECOND)
        e2 = _eq("T'", "=", r"L'\,\frac{v}{c^2}", primed=(0,)).move_to([-3.6, 0.02, 0])
        e2[2][0:2].set_color(ACCENT)
        e3 = _eq("L'", "=", r"\frac{D}{\gamma}", primed=(0,)).move_to([-3.6, -0.95, 0])
        e3[2][0].set_color(SECOND)
        # the track's picture runs on under the veil: the train's dials turn
        # slower than the track's while the lines say so
        bot.A_stop = None                  # left over from the flash: it would stop the run at once
        self.play(veil.animate.set_fill(opacity=0.72),
                  *[P.untag("bot", k) for k in KINDS if ("bot", k) in P.tags],
                  bot.arate.animate.set_value(0.12), run_time=0.7)
        # one line at a time, each held; the voice pauses
        for e in (e1, e2, e3):
            self.play(FadeIn(e, shift=UP * 0.1), run_time=0.6)
            self.wait(0.5)
        e4 = _eq("T'", "=", r"\frac{D}{\gamma}\,\frac{v}{c^2}", primed=(0,)).move_to([-3.6, 0.02, 0])
        self.play(TransformMatchingShapes(VGroup(e2, e3), e4), run_time=1.1)
        self.wait(0.8)
        box = MathTex(r"\boxed{T' = \frac{T}{\gamma}}").scale(1.0).move_to([-3.6, 0.02, 0])
        self.play(TransformMatchingShapes(VGroup(e1, e4), box), run_time=1.2)
        cue("Nothing about this moment was special")
        self.play(*[P.untag("bot", k) for k in KINDS if ("bot", k) in P.tags],
                  box.animate.scale(0.8)
                  .move_to([-4.3, TOP_YC + 0.55, 0]), veil.animate.set_fill(opacity=0.0),
                  run_time=1.0)
        self.remove(veil)
        # slow enough that the train stays in the frame to the section's end
        self.play(bot.arate.animate.set_value(0.05), run_time=0.8)
        # the camera takes half the train's drift, so the train stays inside the
        # frame to the end (its front clipped at the right edge)
        x_follow0, cam_follow0 = bot.X.get_value(), bot.camg.get_value()
        follow = lambda dt: bot.camg.set_value(cam_follow0 + 0.5 * (bot.X.get_value() - x_follow0))
        self.add_updater(follow)
        cue("every clock on the train runs slow for me")
        self.play(*P.flash_pulse("bot", ("tn_rear", "tn_front")), run_time=1.2)
        # the key term as it is named (as "length contraction" was), in my
        # picture's free corner; then what it took, on the clocks
        cue("This is called time dilation")
        term = MathTex(r"\text{time dilation}", color=FG).scale(0.85).move_to([-3.4, 0.2, 0])
        self.play(FadeIn(term, shift=DOWN * 0.1), run_time=0.6)
        cue("Only readings taken at events")
        self.play(*P.flash_pulse("top", ("tr_rear", "tr_front")),
                  *P.flash_pulse("bot", ("tr_rear", "tr_front")), run_time=1.2)
        cue("on clocks that each of us set for ourselves")
        self.play(*P.flash_pulse("top", ("tn_rear", "tn_front")),
                  *P.flash_pulse("bot", ("tr_rear", "tr_front")), run_time=1.2)
        cue("the ticking of a clock")
        self.play(*P.flash_pulse("bot", ("tn_rear", "tn_front")), run_time=1.2)
        # back to the arrivals, as S2Meeting opens (ClockPanes.held("meeting"))
        cue.until("By our postulate, it has to work the other way round too", before=1.3)
        self.remove_updater(follow)
        bot.arate.set_value(0.0)
        top.arate.set_value(0.0)
        ta = top.arrivals()[0]
        self.play(FadeOut(box), FadeOut(term), bot.A.animate.set_value(tf_b + 0.12), top.A.animate.set_value(ta + 0.15),
                  bot.camg.animate.set_value(cam_follow0),
                  P.paths.animate.set_value(1.0), run_time=1.2, rate_func=smooth)
        cue.until("By our postulate, it has to work the other way round too")


# the free column left of the trains, between the two pictures
SIDE_EQ = np.array([-3.5, 0.05, 0.0])
# the meeting's ratio, in the gap between the two pictures: left of
# both trains, above the lower picture's train
MEET_EQ = np.array([-3.6, 1.0, 0.0])


class S2Meeting(ZoomScene):
    """The other way round, then times in general:
    in the train's picture the track's front clock slides back to the
    train's rear clock, the readings there work out to 1/gamma; then
    t' = t/gamma - v x'/c^2 with x' put in, morphing into
    t' = gamma (t - v x/c^2), its two parts lit; the two comparisons, each
    in its own "now"."""

    def construct(self):
        cue = Cues(self, "By our postulate, it has to work the other way round too")
        P = ClockPanes(self, cue.t0)
        P.held("meeting")
        top, bot = P.top, P.bot
        ta = top.arrivals()[0]
        tr_b = bot.arrivals()[0]
        Lp = P.lengths()[1]                    # your train, in your picture: L'
        D = P.K() * P.lengths()[0]             # my clocks' distance, in mine: D = gamma L'
        t_meet = ta + Lp / V                   # yours: my front clock crosses L' at v
        b_meet = tr_b + D / V                  # mine: your rear wall crosses D at v
        # the meeting made clear by the pictures alone: each of
        # us works out only our own clock, in our own picture, where it is at
        # rest: you L'/v, as my front clock crosses your train; me D/v, as
        # your rear wall crosses my marks. Both pictures start at their own
        # time 0 and run to the same meeting; then the readings are traded
        # (one event, so everyone agrees), each tag "from -> to"
        self.play(P.untag("top", "tr_rear"), P.arrow.animate.set_value(0.0),
                  top.lamp_on.animate.set_value(0.0), bot.lamp_on.animate.set_value(0.0),
                  bot.A.animate.set_value(tr_b), run_time=1.0, rate_func=smooth)
        cue("with the very same clocks")
        self.play(P.span("top", "tn", "L'"), P.span("bot", "tr", "D"),
                  P.tag("top", "tn_rear", "0", side=LEFT), P.tag("bot", "tn_rear", "0"),
                  *P.flash_pulse("top", ("tn_rear", "tr_front")), *P.flash_pulse("bot", ("tn_rear",)),
                  run_time=0.9)
        cue("In your picture, my front clock slides back")
        run_t = cue.peek("everyone agrees on both readings") - self.time - 0.2
        self.play(top.A.animate.set_value(t_meet), bot.A.animate.set_value(b_meet),
                  run_time=run_t, rate_func=rate_functions.ease_in_out_sine)
        cue("everyone agrees on both readings")
        # each works out their own clock...
        self.play(*P.flash_pulse("top", ("tn_rear", "tr_front")), *P.flash_pulse("bot", ("tn_rear", "tr_front")),
                  P.tag("top", "tn_rear", r"0 \to L'/v"), P.tag("bot", "tr_front", r"D/v"), run_time=0.8)
        # ...and takes the other's reading, of the same event
        self.play(P.tag("top", "tr_front", r"T \to D/v"), P.tag("bot", "tn_rear", r"0 \to L'/v"),
                  run_time=0.8)
        cue("Work them out")
        veil = Rectangle(width=16, height=9, stroke_width=0).set_fill(BG_DARK, 0.0)
        self.add(veil)
        # for you: mine went from T to D/v while yours went from 0 to L'/v
        m1 = MathTex(r"\frac{D/v - T}{L'/v}").scale(0.85).move_to(MEET_EQ)
        # the picture the rest of the scene comes back to: mine just after
        # the front arrival, as S2Rule left it (the meeting has the train
        # half out of the frame)
        a_bot0 = bot.arrivals()[1] + 0.12
        self.play(veil.animate.set_fill(opacity=0.45), FadeIn(m1), run_time=0.6)
        self.wait(0.4)
        m1b = MathTex(r"\frac{D/v - D\,v/c^2}{L'/v}").scale(0.85).move_to(MEET_EQ)
        self.play(TransformMatchingShapes(m1, m1b), run_time=0.8)
        self.wait(0.35)
        m15 = MathTex(r"\frac{D}{L'}\left(1 - \frac{v^2}{c^2}\right)").scale(0.85).move_to(MEET_EQ)
        self.play(TransformMatchingShapes(m1b, m15), run_time=0.9)
        self.wait(0.35)
        dg = MathTex(r"D = \gamma\,L'").scale(0.75).next_to(m15, DOWN, 0.3)
        m2 = MathTex(r"\gamma\left(1 - \frac{v^2}{c^2}\right)").scale(0.85).move_to(MEET_EQ)
        self.play(FadeIn(dg, shift=UP * 0.1), run_time=0.5)
        self.play(TransformMatchingShapes(m15, m2), run_time=0.9)
        self.wait(0.35)
        m3 = MathTex(r"\frac{1}{\gamma}").scale(0.95).move_to(MEET_EQ)
        self.play(TransformMatchingShapes(m2, m3), FadeOut(dg), run_time=0.8)

        # times in general: the rear clock's t/gamma, and the delay of the
        # train's clock where it happens; x' put in
        cue("Now we can write it in general")
        # under the veil the track's picture runs on slowly through the algebra
        # (it held dead still for half a minute)
        bot.A_stop = None                  # left over from the flash: it would stop the run at once
        self.play(FadeOut(m3), P.untag("top", "tn_rear"), P.untag("top", "tr_front"),
                  P.untag("bot", "tn_rear"), P.untag("bot", "tr_front"),
                  P.unspan("top", "tn"), P.unspan("bot", "tr"),
                  veil.animate.set_fill(opacity=0.72), bot.arate.animate.set_value(0.12), run_time=0.6)
        cue("If I tell you where and when something happens")
        self.play(*P.flash_pulse("bot", ("tr_rear", "tr_front")), run_time=1.0)
        cue("Your rear clock shows t over gamma")
        t1 = MathTex("t'", "=", r"\frac{t}{\gamma}").scale(0.9).move_to(DOWN * 0.1)
        t1[0].set_color(ACCENT)
        self.play(Write(t1), run_time=0.9)
        cue("since it runs slow")
        self.play(t1[2].animate(rate_func=there_and_back).scale(1.25).set_color(ACCENT), run_time=1.0)
        cue("by x′ v over c squared")
        t2 = MathTex("t'", "=", r"\frac{t}{\gamma}", "-", r"\frac{v\,x'}{c^2}").scale(0.9).move_to(DOWN * 0.1)
        t2[0].set_color(ACCENT)
        self.play(TransformMatchingTex(t1, t2), run_time=0.9)
        cue("just like our rule says")
        self.play(t2[4].animate(rate_func=there_and_back).scale(1.2).set_color(LIGHT), run_time=1.0)
        cue("Put in x′ from before")
        t3 = MathTex("t'", "=", r"\frac{t}{\gamma}", "-", r"\frac{v\,\gamma\,(x - v\,t)}{c^2}").scale(0.9).move_to(DOWN * 0.1)
        t3[0].set_color(ACCENT)
        self.play(TransformMatchingTex(t2, t3), run_time=1.0)
        self.wait(0.8)
        t4 = MathTex("t'", "=", r"\gamma", r"\left(\frac{t}{\gamma^2} + \frac{v^2\,t}{c^2} - \frac{v\,x}{c^2}\right)").scale(0.9).move_to(DOWN * 0.1)
        t4[0].set_color(ACCENT)
        self.play(TransformMatchingTex(t3, t4), run_time=1.0)
        self.wait(0.8)
        cue("[result]")
        t5 = MathTex("t'", "=", r"\gamma", r"\left(t - ", r"\frac{v\,x}{c^2}", r"\right)").scale(1.0).move_to(DOWN * 0.1)
        t5[0].set_color(ACCENT)
        self.play(TransformMatchingTex(t4, t5), run_time=1.1)
        # each part read off the pictures: the
        # veil thins, the track's train comes back, the light's ways glow
        cue("v x over c squared, the same shape")
        bot.arate.set_value(0.0)
        # the veil thins, so the line steps aside into the free left column,
        # off the trains (no label over the picture)
        self.play(t5[4].animate(rate_func=there_and_back).scale(1.3).set_color(LIGHT),
                  t5.animate.move_to(SIDE_EQ),
                  veil.animate.set_fill(opacity=0.45), bot.A.animate.set_value(a_bot0),
                  run_time=1.2, rate_func=smooth)
        cue("D v over c squared")
        dv = MathTex(r"D\,\frac{v}{c^2}", color=LIGHT).scale(0.75).next_to(t5, DOWN, 0.3)   # off the rail, as g1 below
        self.play(FadeIn(dv, shift=LEFT * 0.1), run_time=0.6)
        cue("It is the delay from the flash, now for any event")
        self.play(P.paths.animate.set_value(1.0), FadeOut(dv), run_time=0.5)
        self.play(P.path_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        # the gamma in front: from slow clocks and shorter
        # lengths together, each part lit in the line before the tidying
        cue("with a gamma in front")
        self.play(t5[2].animate(rate_func=there_and_back).scale(1.4).set_color(ACCENT),
                  bot.arate.animate.set_value(0.35), run_time=1.0)
        cue("from your slow clocks and your shorter lengths together")
        t3b = MathTex("t'", "=", r"\frac{t}{\gamma}", "-", r"\frac{v\,\gamma\,(x - v\,t)}{c^2}").scale(0.9).move_to(SIDE_EQ)
        t3b[0].set_color(ACCENT)
        self.play(TransformMatchingTex(t5, t3b), run_time=0.8)
        self.play(t3b[2].animate(rate_func=there_and_back).scale(1.3).set_color(ACCENT),
                  *P.flash_pulse("bot", ("tn_rear",)), run_time=0.9)
        self.play(t3b[4].animate(rate_func=there_and_back).scale(1.15).set_color(LIGHT), run_time=0.9)
        t5 = MathTex("t'", "=", r"\gamma", r"\left(t - ", r"\frac{v\,x}{c^2}", r"\right)").scale(1.0).move_to(SIDE_EQ)
        t5[0].set_color(ACCENT)
        self.play(TransformMatchingTex(t3b, t5), run_time=0.8)
        # the answer to your guess: L' times gamma is D
        cue("That gamma is what it was missing")
        g1 = MathTex(r"L'\,\frac{v}{c^2}", "?").scale(0.75).next_to(t5, DOWN, 0.3)
        g1[0][0:2].set_color(ACCENT)
        # the lengths named, where they are: L'
        # on your train, then D between my clocks, the veil thinned for them
        self.play(t5[2].animate(rate_func=there_and_back).scale(1.4).set_color(ACCENT),
                  FadeIn(g1, shift=UP * 0.1), P.span("top", "tn", "L'"),
                  veil.animate.set_fill(opacity=0.2), run_time=0.8)
        cue("but L′ times gamma is exactly D")
        self.play(P.span("bot", "tr", "D"), run_time=0.6)
        g2 = MathTex(r"\gamma\,L'", "=", "D").scale(0.75).move_to(g1)
        g2[0][1:3].set_color(ACCENT)
        g2[2].set_color(SECOND)
        self.play(TransformMatchingShapes(g1, g2), run_time=0.9)
        # with it, the light reaches your walls at c: your picture's light lit
        cue("Put our light through this rule")
        self.play(P.paths_top.animate.set_value(1.0), veil.animate.set_fill(opacity=0.25), run_time=0.6)
        cue("it reaches your walls just when it should")
        self.play(P.path_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        cue("Take a step back for a moment")
        bot.arate.set_value(0.0)
        self.play(FadeOut(t5), FadeOut(g2), veil.animate.set_fill(opacity=0.0), bot.A.animate.set_value(a_bot0),
                  P.paths_top.animate.set_value(0.0), P.unspan("top", "tn"), P.unspan("bot", "tr"),
                  run_time=1.0, rate_func=smooth)
        self.remove(veil)

        # each lit as it is named
        cue("From one single flash")                  # the light's delay, the root of it all
        self.play(P.paths.animate.set_value(1.0), run_time=0.4)
        self.play(P.path_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        cue("clocks that are out of step")
        self.play(*P.flash_pulse("top", ("tr_rear", "tr_front")), run_time=1.0)
        cue("trains that are shorter")
        shorter = ValueTracker(0.0)

        def train_lit(k):
            a = shorter.get_value()
            if a < 0.01:
                return VGroup()
            x, L = bot.X.get_value(), bot.L.get_value()
            y = w.Y_FLOOR + w.CAR_H + 0.05
            return w.seg(k, (x - L / 2, y, w.W), (x + L / 2, y, w.W), ACCENT, 16, 0.35 * a)
        bot.over.append(train_lit)
        self.play(shorter.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        cue("and clocks that run slow")
        self.play(*P.flash_pulse("bot", ("tn_rear",)), run_time=1.0)

        # the contradiction, between the two of us (the observers
        # speak where the voice has no picture): the pictures dimmed, you point
        # at me, I point back, and both of us ask
        cue("we seem to have made things worse")
        veil2 = Rectangle(width=16, height=9, stroke_width=0).set_fill(BG_DARK, 0.0)
        self.add(veil2)
        you, me = speakers.pair(self, y=-0.2, dx=2.4, h=1.4)
        self.play(veil2.animate.set_fill(opacity=0.8), you.appear(), me.appear(),
                  you.turn.animate.set_value(1.0), me.turn.animate.set_value(-1.0), run_time=1.0)
        # one clock each (the puzzle is the pair of clocks only)
        cue("Take one of my clocks and one of yours")
        self.play(you.turn.animate(rate_func=there_and_back).set_value(0.4),
                  me.turn.animate(rate_func=there_and_back).set_value(-0.4), run_time=0.8)
        cue("You say mine runs slow")
        self.play(you.point_at(me.head()), run_time=0.6)
        cue("I say exactly the same about yours")
        self.play(you.lower(), me.point_at(you.head()), run_time=0.6)
        cue("So how can both of us be right, this time?")
        self.play(me.lower(), you.ask.animate.set_value(1.0), me.ask.animate.set_value(1.0),
                  run_time=0.7)
        # the same kind of puzzle as our spheres
        cue("It is our puzzle again, in a simpler form")
        self.play(you.turn.animate(rate_func=there_and_back).set_value(0.3),
                  me.turn.animate(rate_func=there_and_back).set_value(-0.3), run_time=1.0)
        cue("Notice that each of these comparisons")
        self.play(veil2.animate.set_fill(opacity=0.0), you.leave(), me.leave(), run_time=0.9)
        self.remove(veil2)

        # each compared in its own "now": a line across each picture, between
        # the two places compared (the bridge to the diagram's slices)
        nows = {"bot": ValueTracker(0.0), "top": ValueTracker(0.0)}

        def now_line(pn, k1, k2, col):
            def layer(k):
                a = nows[pn].get_value()
                if a < 0.01:
                    return VGroup()
                wd = P.wd(pn)
                p1, p2 = P.clock_at(wd, k1), P.clock_at(wd, k2)
                xa, xb = min(p1[0], p2[0]) - 1.6, max(p1[0], p2[0]) + 1.6
                return VGroup(w.seg(k, (xa, p1[1], p1[2]), (xb, p1[1], p1[2]), col, 14, 0.25 * a),
                              w.seg(k, (xa, p1[1], p1[2]), (xb, p1[1], p1[2]), col, 3.5, 0.9 * a))
            return layer
        bot.over.append(now_line("bot", "tn_rear", "tn_front", SECOND))
        top.over.append(now_line("top", "tr_rear", "tr_front", ACCENT))
        cue("so each needed a moment across a distance")
        self.play(P.paths.animate.set_value(0.0), nows["bot"].animate.set_value(1.0), run_time=0.8)
        self.play(nows["top"].animate.set_value(1.0), run_time=0.8)
        cue("and each of us used our own")
        self.play(*P.flash_pulse("bot", ("tn_rear", "tn_front")),
                  *P.flash_pulse("top", ("tr_rear", "tr_front")), run_time=1.2)
        cue("So to see how both of us can be right")
        self.play(nows["bot"].animate(rate_func=there_and_back).set_value(0.5),
                  nows["top"].animate(rate_func=there_and_back).set_value(0.5), run_time=1.2)
        cue("we need to see both of our moments at once")
        self.play(nows["bot"].animate(rate_func=there_and_back).set_value(1.6),
                  nows["top"].animate(rate_func=there_and_back).set_value(1.6),
                  run_time=max(0.6, min(1.2, cue.left("So how can we see both") - 2.4)))
        # on into the diagram
        cue.until("So how can we see both", before=2.3)
        self.play(P.clk_on.animate.set_value(0.0), top.alpha.animate.set_value(0.0),
                  nows["bot"].animate.set_value(0.0), nows["top"].animate.set_value(0.0),
                  run_time=0.8)
        self.play(P.cy_b.animate.set_value(S3_CY), P.badge_up.animate.set_value(1.0),
                  bot.A.animate.set_value(-0.4),
                  run_time=max(0.5, min(1.7, cue.left("So how can we see both") - 0.05)),
                  rate_func=smooth)
        bot.over.remove(train_lit)
        cue.until("So how can we see both")
        save_state("S2MeetingBottom", bot)
