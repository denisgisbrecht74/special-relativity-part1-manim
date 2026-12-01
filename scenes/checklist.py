"""The checklist: why the two chapters after the marks are
there. "our pictures have to agree on every event, on where it happens and
when" (7:49) becomes two boxes; they come back as each is settled. Not scenes
of the film: transparent overlays, laid over the finished film on a track of
their own in the edit, each from nothing to nothing (render with `-t`). White, as everything both observers agree on.

Times are film times; START[...] is each clip's first frame.
    A  7:41.5   not the same light (found at 5:35); the same world? where, when
    B  8:31.0   the rear marks do not line up: where crossed out
    C 10:46.0   each mark on the same division: where ticked
    D 13:14.0   where ticked; "That leaves when things happen"
    E 17:51.5   the light reaches your walls just when it should: when ticked
    F 24:26.0   "And that is how both of us can be right": not the same light, and the
                same world: its question mark becomes a tick

A stands between the two figures, F right of the spheres; B to E in the corner.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from manim import *
from theme import FG

START = dict(A=461.5, B=511.0, C=646.0, D=794.0, E=1071.5, F=1466.0)
X, Y = 4.92, (3.5, 2.96, 2.44)
GAP = 0.60                               # the light's line above the rest (A, F)
DIM = 0.4


class _Check(Scene):
    key = "A"
    x0, top = X, Y[0]                      # the list's left edge and its first line
    hs = 0.72                              # the headings' scale

    def mark(self, m):
        """A tick after a line."""
        c = m.get_right() + RIGHT * 0.36
        c[1] = m[0][0].get_center()[1]
        return VMobject().set_points_as_corners([c + [-0.14, 0.02, 0], c + [-0.04, -0.10, 0],
                                                 c + [0.20, 0.22, 0]]).set_stroke(FG, 6)

    def line(self, *tex, y):
        m = MathTex(*[r"\text{%s}" % t for t in tex], color=FG).scale(self.hs)
        ref = MathTex(r"\text{w}", color=FG).scale(self.hs)
        base = min(g.get_bottom()[1] for g in m[0][1:3])   # on the letters' baseline
        m.align_to([self.x0, 0, 0], LEFT)
        return m.shift(UP * (y - ref.height / 2 - base))

    def row(self, word, y):
        b = Square(0.34, color=FG, stroke_width=3).move_to([self.x0 + 0.17, y, 0])
        t = MathTex(r"\text{%s}" % word, color=FG).scale(0.85)
        ref = MathTex(r"\text{w}", color=FG).scale(0.85)
        t.next_to(b, RIGHT, 0.22)
        t.shift(UP * (y - 0.03 - (t.get_bottom()[1] + ref.height / 2)))      # on one baseline
        c, d = b.get_center(), 0.10
        return dict(
            base=VGroup(b, t),
            tick=VMobject().set_points_as_corners([c + [-0.13, 0.02, 0], c + [-0.03, -0.10, 0],
                                                   c + [0.22, 0.24, 0]]).set_stroke(FG, 6),
            cross=VGroup(Line(c + [-d, -d, 0], c + [d, d, 0]), Line(c + [-d, d, 0], c + [d, -d, 0]))
            .set_stroke(FG, 5))

    def setup(self):
        dy = self.top - Y[0]
        self.head = self.line("same world", "?", y=Y[0] + dy - 0.02)
        self.where, self.when = self.row("where", Y[1] + dy), self.row("when", Y[2] + dy)

    def to(self, t):
        """Wait until film time t (whole frames)."""
        d = round((t - START[self.key] - self.time) * 30) / 30
        if d > 1e-3:
            self.wait(d)

    def show(self, *m, t, rt=0.5):
        self.to(t)
        self.play(*[FadeIn(x) for x in m], run_time=rt)

    def lit(self, r, o, extra=()):
        return [r["base"][0].animate.set_stroke(opacity=o), r["base"][1].animate.set_fill(opacity=o),
                *[x.animate.set_stroke(opacity=o) for x in extra]]

    def dim_now(self, r, o):
        r["base"][0].set_stroke(opacity=o)
        r["base"][1].set_fill(opacity=o)

    def out(self, t, rt=0.5):
        self.to(t)
        self.play(*[FadeOut(m) for m in list(self.mobjects)], run_time=rt)
        self.wait(1 / 30)


class A(_Check):
    key = "A"
    x0, top, hs = -1.7, 3.0, 0.8

    def construct(self):
        a, b = self.where, self.when
        light = self.line("not the same light", y=self.top + GAP)
        tick = self.mark(light)
        self.show(light, t=462.3)                      # "brings us back to our question"
        self.play(Create(tick), run_time=0.4)
        self.show(self.head, t=464.9)                  # "the same world"
        self.show(a["base"], t=472.6)                  # "on where it happens"
        self.show(b["base"], t=473.6)                  # "and when"
        self.to(477.6)                                 # "has to happen at the same spot"
        self.play(*self.lit(b, DIM), run_time=0.6)
        self.out(481.4)                                # before the view moves


class B(_Check):
    key = "B"

    def construct(self):
        a, b = self.where, self.when
        self.dim_now(b, DIM)
        self.show(self.head, a["base"], b["base"], t=511.1)
        self.to(512.07)                                # "do not describe the same world"
        self.play(Create(a["cross"]), run_time=0.5)
        self.out(516.2)


class C(_Check):
    key = "C"

    def construct(self):
        a, b = self.where, self.when
        self.dim_now(b, DIM)
        self.show(self.head, a["base"], b["base"], a["cross"], t=646.5)
        self.to(650.1)
        self.play(FadeOut(a["cross"]), run_time=0.35)
        self.play(Create(a["tick"]), run_time=0.5)     # "the same spot"
        self.out(651.95, 0.4)


class D(_Check):
    key = "D"

    def construct(self):
        a, b = self.where, self.when
        self.dim_now(b, DIM)
        self.show(self.head, a["base"], b["base"], a["tick"], t=794.3)     # "at the same spots"
        self.to(801.1)                                 # "That leaves when things happen"
        self.play(*self.lit(a, DIM, (a["tick"],)), *self.lit(b, 1.0), run_time=0.7)
        self.out(818.0)


class E(_Check):
    key = "E"

    def construct(self):
        a, b = self.where, self.when
        self.dim_now(a, DIM)
        a["tick"].set_stroke(opacity=DIM)
        self.show(self.head, a["base"], b["base"], a["tick"], t=1071.8)
        self.to(1075.5)                                # "just when it should"
        self.play(Create(b["tick"]), *self.lit(a, 1.0, (a["tick"],)), run_time=0.6)
        self.out(1077.15, 0.5)


class F(_Check):
    key = "F"
    x0, top, hs = 2.95, 2.9, 0.8

    def construct(self):
        a, b = self.where, self.when
        light = self.line("not the same light", y=self.top + GAP)
        tick = self.mark(light)
        self.show(light, tick, self.head, a["base"], b["base"], a["tick"], b["tick"], t=1466.5)
        self.to(1469.0)                                # "can be right"
        self.play(FadeOut(self.head[1]), run_time=0.25)
        self.play(Create(self.mark(VGroup(self.head[0]))), run_time=0.4)
        self.out(1470.25, 0.35)
