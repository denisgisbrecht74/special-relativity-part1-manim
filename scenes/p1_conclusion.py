"""The conclusion: back on the
diagram from the cone, what we found, everyday speeds, what it took, the
teaser into Part 2, the outro.

  P1Found   from S3Answer's last frame (the cone in 3D) the picture turns
            back flat onto the flash's diagram, both observers' lines over
            it; the three things we gave up named as they are said, struck
            through; the observer knob ("different times and positions"),
            the Lorentz pair ("translate"), the events lit ("agree
            completely"); the speed down to everyday speeds, the train's
            lines falling onto mine, the pair turning into the one we knew
  P1End     what it took (the two of us for the postulate, a mark); then
            the teaser: your tilted line through both
            arrivals, a faster observer's tilting further until it passes
            above the front arrival, the order flipped; a ball from the rear
            arrival to the front one, and in the faster frame it is caught
            before it is thrown; E = mc^2 named on its words; the outro on
            the stage, the train running on

Physics as in s3_spacetime (c = 1, v = 0.6): the arrivals at (c t, x) =
(1.5, -1.5) and (6, 6); a line of simultaneity of an observer at u has
slope u; through the rear arrival it passes above the front one once
u > 0.6 (the faster observer here at UG = 0.7, so that both arrivals stay
inside the diagram in that frame too; at 0.8 the rear one, x' = -4.5, left
it). The ball between them would
need 7.5 / 4.5 = 1.67 c in my frame; for the observer at 0.7 the front
arrival comes first (c t' = 1.40 (6 - 4.2) = 2.52 against 1.40 (1.5 +
1.05) = 3.57).
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from manim import *

import spacetime as stx
import world as w
from narration import Cues
from theme import ACCENT, FG, SECOND, THIRD, ZoomScene
from s3_spacetime import (SliceStage, Diagram, P, _clip, observer_knob, strip_camera,
                          lorentz_pair, V, TT, BIG, go_big)

BG_DARK = "#12131A"
UG = 0.7                                 # the faster observer of the teaser


def flash_diagram(st, D):
    """The flash's diagram, both observers' lines, the track's view, big."""
    F = st.F
    st.u.set_value(0.0)
    strip_camera(st)
    st.flash_on = True
    st.lamp_on.set_value(1.0)
    st.now.set_value(F.tf + 0.4)
    for t in (D.axes, D.walls, D.lampl, D.light, D.events, D.marks, D.mark_grow, D.dim):
        t.set_value(1.0)
    D.top.set_value(TT)
    D.slice_a.set_value(0.0)
    D.tilt_a.set_value(0.0)
    D.grid_tr.set_value(0.45)
    D.grid_tn.set_value(0.45)
    D.vk.set_value(V)
    BIG.set_value(1.0)
    for n in list(D.lab):
        D.lab[n][1].set_value(0.0)


def icon_mark():
    return VGroup(Line(LEFT * 0.9, RIGHT * 0.9, color=SECOND, stroke_width=3),
                  Line(LEFT * 0.9 + DOWN * 0.18, RIGHT * 0.9 + DOWN * 0.18, color=SECOND,
                       stroke_width=2).set_stroke(opacity=0.6),
                  *[Line(RIGHT * x + DOWN * 0.18, RIGHT * x, color=SECOND, stroke_width=2)
                    .set_stroke(opacity=0.6) for x in (-0.6, -0.2, 0.2, 0.6)],
                  Line(UP * 0.05, DOWN * 0.45, color=FG, stroke_width=5),
                  Dot(DOWN * 0.45, radius=0.08, color=FG))


COL_X = 5.3                              # the column right of the big diagram


# glyphs of lorentz_pair's right-hand sides that survive at everyday speeds:
# gamma ( x - v t ) keeps x - v t; gamma ( t - v x / c^2 ) keeps t
_KEEP = ((2, 6), (2, 3))


def morph_pair(e1, e2, g1, g2, reverse=False):
    """The Lorentz pair (e1, e2) morphed into the Galilean (g1, g2), or back
    with reverse: the pieces both share move, the rest fades where it sits.
    Returns the animations and the pieces to remove after the play (the
    finished pair is then added whole)."""
    anims, temp = [], []
    for e, g, (a, b) in ((e1, g1, _KEEP[0]), (e2, g2, _KEEP[1])):
        pairs = [(e[0], g[0]), (e[1], g[1]), (e[2][a:b], g[2])]
        extra = [m for i, m in enumerate(e[2]) if not a <= i < b]
        for lo, ga in pairs:
            src, dst = (ga, lo) if reverse else (lo, ga)
            src = src.copy() if reverse else src
            if reverse:
                temp.append(src)
            anims.append(Transform(src, dst.copy()))
            temp.append(anims[-1].mobject)
        for m in extra:
            if reverse:
                c = m.copy()
                temp.append(c)
                anims.append(FadeIn(c, scale=0.6))
            else:
                anims.append(FadeOut(m, scale=0.6))
    return anims, temp

class P1Found(ZoomScene):
    def construct(self):
        cue = Cues(self, "So, what did we actually find")
        st = SliceStage(self, cue.t0)
        D = Diagram(self, st)
        F = st.F
        # S3Answer ends on the hook's two pictures; the
        # flash's diagram, big, both observers' grids, comes in after them
        flash_diagram(st, D)
        D.alpha.set_value(0.0)
        self.play(D.alpha.animate.set_value(1.0), run_time=0.9)
        self.play(D.glow["events"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        # different times and positions: the observer knob
        cue("You and I give the same events")
        knob, turn = observer_knob(self, st)
        self.play(knob.animate.set_value(1.0), run_time=1.8,
                  rate_func=smooth)
        cue("But each of us can translate")
        pair = lorentz_pair()
        e1, e2, frame = pair                 # added one by one: a line morphed inside a group
        self.play(Write(e1), Write(e2), Create(frame), run_time=1.2)   # stays drawn
        self.play(knob.animate.set_value(0.0), run_time=1.8, rate_func=smooth)
        cue("And on the events themselves")
        self.play(D.glow["events"].animate(rate_func=there_and_back).set_value(1.2), run_time=1.2)
        self.play(knob.animate.set_value(1.0), run_time=1.1, rate_func=smooth)
        self.play(knob.animate.set_value(0.0), run_time=1.1, rate_func=smooth)
        self.remove_updater(turn)

        # everyday speeds: the train's lines fall onto the track's
        cue("At everyday speeds")
        beta = ValueTracker(V)
        g_hi = ValueTracker(0.0)

        def readout():
            b, h = beta.get_value(), g_hi.get_value()
            g_line = VGroup(MathTex(r"\gamma", "=").scale(0.75),
                            DecimalNumber(1 / math.sqrt(1 - b * b), num_decimal_places=4)
                            .scale(0.75)).arrange(RIGHT, buff=0.1)
            return VGroup(VGroup(MathTex("v", "=").scale(0.75),
                                 DecimalNumber(b, num_decimal_places=3).scale(0.75),
                                 MathTex("c").scale(0.75)).arrange(RIGHT, buff=0.1),
                          g_line.scale(1 + 0.25 * h).set_color(
                              interpolate_color(ManimColor(FG), ManimColor(ACCENT), h))) \
                .arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([COL_X, -0.4, 0])
        ro = always_redraw(readout)
        self.play(FadeIn(ro), D.dim.animate.set_value(0.3), run_time=0.8)
        self.add_updater(lambda dt: D.vk.set_value(beta.get_value()))
        cue("gamma is so close to one")
        self.play(beta.animate.set_value(0.001),
                  run_time=max(1.2, min(3.0, cue.left("and every formula turns back") - 0.9)),
                  rate_func=smooth)
        self.play(g_hi.animate(rate_func=there_and_back).set_value(1.0), run_time=0.8)
        cue("and every formula turns back")
        g1 = MathTex("x'", "=", r"x - v\,t").scale(0.8).move_to(e1)
        g2 = MathTex("t'", "=", "t").scale(0.8).move_to(e2)
        for g in (g1, g2):
            g[0].set_color(ACCENT)
        # a morph, not a cross-fade (the two lines on top of each
        # other read as a jumble): x', t', = and the x - vt / t that stay
        # slide to their place, the gamma, the brackets and the vx/c^2 fade
        # where they are
        anims, temp = morph_pair(e1, e2, g1, g2)
        self.play(*anims, run_time=1.2)
        self.remove(e1, e2, *temp)
        self.add(g1, g2)
        gal = VGroup(g1, g2)
        cue("That is why it feels so strange")
        self.play(gal.animate(rate_func=there_and_back).scale(1.08), run_time=1.0)
        cue("We never get to see it")
        back = lorentz_pair()
        ro.clear_updaters()                  # a faded always_redraw would re-add itself
        anims, temp = morph_pair(back[0], back[1], g1, g2, reverse=True)
        self.remove(g1, g2)                  # their copies move in their place
        self.play(*anims,
                  beta.animate.set_value(V), FadeOut(ro), D.dim.animate.set_value(1.0),
                  run_time=max(1.0, min(2.0, cue.left("And look at how little it took") - 0.1)),
                  rate_func=smooth)
        self.remove(g1, g2, *temp)
        self.add(back[0], back[1])
        cue.until("And look at how little it took")


def found_end(st, D):
    flash_diagram(st, D)
    pair = lorentz_pair()
    return pair


# the next video's card (P1End): scale of the frame and centre, in scene units;
# the edit lays the preview clip at the same place
CARD_SCALE, CARD_C = 0.72, (0.4, 0.1, 0.0)
CARD_W, CARD_H = 14.222 * CARD_SCALE, 8.0 * CARD_SCALE


class P1End(ZoomScene):
    def construct(self):
        cue = Cues(self, "And look at how little it took")
        st = SliceStage(self, cue.t0)
        st.u3 = UG
        D = Diagram(self, st)
        F = st.F
        pair = found_end(st, D)
        self.add(pair)
        # what we put in
        put_in = VGroup(VGroup(w.person_icon(SECOND, h=0.9, at=LEFT * 0.35),
                               w.person_icon(ACCENT, h=0.9, at=RIGHT * 0.35)),
                        icon_mark()).arrange(DOWN, buff=0.7).move_to([COL_X, -0.2, 0])
        cue("One postulate")
        self.play(FadeOut(pair, rate_func=squish_rate_func(smooth, 0.0, 0.5)),
                  FadeIn(put_in[0], rate_func=squish_rate_func(smooth, 0.5, 1.0)), run_time=0.7)
        cue("the same for every inertial observer")
        self.play(put_in[0].animate(rate_func=there_and_back).scale(1.15),
                  D.grid_tr.animate(rate_func=there_and_back).set_value(0.9),
                  D.grid_tn.animate(rate_func=there_and_back).set_value(0.9), run_time=1.2)
        cue("what happens is the same for everyone")
        self.play(FadeIn(put_in[1]), run_time=0.5)
        self.play(D.glow["events"].animate(rate_func=there_and_back).set_value(1.2),
                  put_in[1].animate(rate_func=there_and_back).scale(1.2), run_time=1.0)
        cue("the core of special relativity")
        self.play(D.glow["light"].animate(rate_func=there_and_back).set_value(1.0),
                  D.glow["walls"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.4)
        # our slices leave something open: the two "now"s through the rear arrival
        cue("because one thing is still open")
        self.play(FadeOut(put_in), D.grid_tr.animate.set_value(0.0), D.grid_tn.animate.set_value(0.0),
                  run_time=0.8)
        st.now.set_value(F.tr)
        D.tilt_k.set_value(F.tr - V * F.rear_event[1])
        self.play(D.slice_a.animate.set_value(1.0), D.tilt_a.animate.set_value(1.0), run_time=0.9)

        # the teaser: how far can it tilt?
        slope = ValueTracker(V)

        def mline(col, sl):
            def build():
                a = F.rear_event
                k, uu = a[0] - sl() * a[1], st.u.get_value()
                # turned with the diagram, cut by its edge
                seg_ = _clip(stx.boost(k - 40 * sl(), -40, uu), stx.boost(k + 40 * sl(), 40, uu), TT)
                if seg_ is None:
                    return VGroup()
                (ta, xa), (tb, xb) = seg_
                return Line(P(ta, xa), P(tb, xb), color=col, stroke_width=3.5)
            return build
        cue("how far can it tilt?")
        self.play(D.glow["tilt"].animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        cue("Tilt it a little further")
        self.play(D.label("m_g", mline(THIRD, lambda: slope.get_value())), run_time=0.4)
        trail = [V + (UG - V) * f for f in (0.33, 0.66)]

        def passed():
            out = VGroup()
            for sl in trail:
                if slope.get_value() >= sl:
                    out.add(mline(THIRD, lambda sl=sl: sl)().set_stroke(width=2, opacity=0.4))
            return out
        self.play(D.label("m_trail", passed), run_time=0.1)
        self.play(slope.animate.set_value(UG),
                  run_time=max(1.6, cue.left("and the front wall lights up first") - 0.05),
                  rate_func=smooth)
        cue("and the front wall lights up first")
        self.play(D.glow["front"].animate(rate_func=there_and_back).set_value(1.4), run_time=1.2)
        cue("So the order of two events can flip")
        self.play(D.glow["rear"].animate(rate_func=there_and_back).set_value(1.2),
                  D.glow["front"].animate(rate_func=there_and_back).set_value(1.2), run_time=1.2)

        # a ball from one to the other
        cue("Now imagine something could get from one of those events")
        self.play(D.unlabel("m_trail"), D.slice_a.animate.set_value(0.0), D.tilt_a.animate.set_value(0.0),
                  run_time=0.6)
        ball = ValueTracker(0.0)

        def ball_path():
            uu = st.u.get_value()
            a = stx.boost(F.tr, -F.tr, uu)
            b = stx.boost(F.tf, F.tf, uu)
            f = ball.get_value()
            p = (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
            return VGroup(DashedLine(P(*a), P(*b), color=THIRD, stroke_width=3, dash_length=0.1),
                          w.glow(P(*p), THIRD, 0.3, strength=1.0),
                          Dot(P(*p), radius=0.09, color=THIRD))
        self.play(D.label("ball", ball_path), run_time=0.5)
        self.play(ball.animate.set_value(1.0), run_time=1.6, rate_func=smooth)
        # in the faster frame: caught (the front arrival) before thrown; its line of
        # simultaneity turns along and lies level, above the front arrival
        cue("Could it be caught before it is thrown?")
        knob, turn = observer_knob(self, st)
        room = max(2.0, cue.left("Could an effect come before its cause?") - 0.05)
        self.play(knob.animate.set_value(UG / V), run_time=0.5 * room, rate_func=smooth)
        self.play(ball.animate.set_value(0.0), run_time=0.15 * room, rate_func=smooth)
        self.play(ball.animate.set_value(1.0), run_time=0.35 * room, rate_func=smooth)
        cue("Could an effect come before its cause?")
        self.play(D.glow["front"].animate(rate_func=there_and_back).set_value(1.4), run_time=1.0)
        self.play(D.glow["rear"].animate(rate_func=there_and_back).set_value(1.4), run_time=1.0)
        cue("And if not, what stops it?")
        self.play(knob.animate.set_value(0.0),
                  run_time=max(1.0, min(2.0, cue.left("That is the question of the next video") - 0.05)),
                  rate_func=smooth)
        self.remove_updater(turn)
        # the next video, previewed in a card: the frame is
        # drawn here, the clip (Part 2's scenes, not in this repository)
        # is laid into it in the edit
        cue("That is the question of the next video")
        card = RoundedRectangle(width=CARD_W, height=CARD_H, corner_radius=0.12, color=FG,
                                stroke_width=2.5).move_to(CARD_C)
        part2 = MathTex(r"\text{Part 2}", color=FG).scale(0.75).next_to(card, UP, 0.12).align_to(card, LEFT)
        self.play(D.alpha.animate.set_value(0.12), D.unlabel("ball"), D.unlabel("m_g"), Create(card), FadeIn(part2),
                  run_time=0.4)

        # the outro: the stage, the train running on. The card stays
        # open until the thanks
        cue("Thank you very much for watching")
        st.flash_on = False
        rate = ValueTracker(0.0)

        def run(dt):
            st.now.increment_value(rate.get_value() * dt)
        self.add_updater(run)
        self.play(FadeOut(card), FadeOut(part2),
                  D.alpha.animate.set_value(0.0), st.alpha.animate.set_value(1.0),
                  st.zoom.animate.set_value(1.0), go_big(False),
                  st.cy.animate.set_value(-0.6), st.elev.animate.set_value(17.0),
                  st.camg.animate.set_value(st.x0 + 6.0), st.now.animate.set_value(-6.0),
                  run_time=1.2, rate_func=smooth)
        ride, cam0 = ValueTracker(0.0), st.camg.get_value()

        def chase(dt):
            tx = st.x0 + F.lamp.at(st.now.get_value(), st.u.get_value())
            st.camg.set_value(cam0 + ride.get_value() * (tx - cam0))
        self.add_updater(chase)
        self.play(rate.animate.set_value(0.9), ride.animate.set_value(1.0),
                  st.elev.animate.set_value(22.0),
                  run_time=max(1.6, cue.left("see you next time") + 1.4), rate_func=smooth)
        # 10 s longer for YouTube's end screen
        self.wait(10.6)
        self.play(st.alpha.animate.set_value(0.0), run_time=1.6)
