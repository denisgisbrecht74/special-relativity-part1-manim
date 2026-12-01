"""The two observers as speakers: where the voice asks a
question or reasons with no picture of its own, "you" (coral, on the train)
and "me" (blue, by the track) act it out, so that a still picture is never
just a still. First choice is always a picture of what is said; this is the
fallback.

The figure is the corner marker's silhouette (`world.person_icon`), no
face. What it can do, each a tracker (0..1) so it animates and holds live:

    turn    leans toward the other speaker (+1: to its right, -1: to its left)
    arm     an arm raised toward `aim` (a screen point): pointing at the
            other one, or at the thing in the picture being talked about
    ask     a "?" above the head (a glyph, not text)
    show    the whole figure

    sp = Speaker(scene, ACCENT, at=[-2.4, 0.4, 0])
    self.play(sp.appear())
    self.play(sp.turn.animate.set_value(1), sp.ask.animate.set_value(1))
    self.play(sp.point_at(other.head()))
"""

import numpy as np
from manim import (VGroup, Line, Circle, RoundedRectangle, MathTex, ValueTracker, always_redraw,
                   UP, RIGHT, ORIGIN)


class Speaker:
    def __init__(self, scene, colour, at=ORIGIN, h=1.3, aim=None):
        self.scene, self.colour, self.h = scene, colour, h
        self.at = np.array(at, dtype=float)
        self.turn = ValueTracker(0.0)
        self.arm = ValueTracker(0.0)
        self.ask = ValueTracker(0.0)
        self.show = ValueTracker(0.0)
        self.aim = np.array(aim if aim is not None else self.at + RIGHT * 2, dtype=float)
        self.q = MathTex("?", color=colour).scale(1.1 * h)
        self.mob = always_redraw(self._draw)
        scene.add(self.mob)

    def head(self):
        h, t = self.h, self.turn.get_value()
        return self.at + UP * 0.44 * h + RIGHT * 0.05 * h * t

    def _draw(self):
        a = self.show.get_value()
        if a < 0.01:
            return VGroup()
        h, t, c = self.h, self.turn.get_value(), self.colour
        at = self.at
        # leaning toward the other: the body shifts a little, the head more
        body = RoundedRectangle(width=0.30 * h, height=0.40 * h, corner_radius=0.12 * h,
                                stroke_width=0).set_fill(c, a)
        body.move_to(at + UP * 0.12 * h + RIGHT * 0.02 * h * t)
        head = Circle(radius=0.105 * h, stroke_width=0).set_fill(c, a).move_to(self.head())
        legs = VGroup(*[Line(at + UP * -0.05 * h + RIGHT * dx * h,
                             at + UP * -0.5 * h + RIGHT * dx * 1.2 * h, color=c,
                             stroke_width=5 * h / 0.62 * 0.6).set_stroke(opacity=a)
                        for dx in (-0.07, 0.07)])
        out = VGroup(legs, body, head)
        r = self.arm.get_value()
        if r > 0.01:
            # the shoulder on the side it points to, the arm swung up toward aim
            side = 1.0 if self.aim[0] >= at[0] else -1.0
            sh = at + UP * 0.26 * h + RIGHT * side * 0.13 * h
            d = self.aim - sh
            d = d / max(np.linalg.norm(d), 1e-6)
            down = np.array([side * 0.15, -1.0, 0.0])
            down /= np.linalg.norm(down)
            v = (1 - r) * down + r * d
            v /= np.linalg.norm(v)
            out.add(Line(sh, sh + 0.42 * h * v, color=c, stroke_width=5 * h / 0.62 * 0.6)
                    .set_stroke(opacity=a))
        q = self.ask.get_value()
        if q > 0.01:
            out.add(self.q.copy().move_to(self.head() + UP * (0.42 + 0.08 * (1 - q)) * h)
                    .set_opacity(q * a))
        return out

    # --- moves (animations to play) -----------------------------------------
    def appear(self):
        return self.show.animate.set_value(1.0)

    def leave(self):
        return self.show.animate.set_value(0.0)

    def point_at(self, p):
        self.aim = np.array(p, dtype=float)
        return self.arm.animate.set_value(1.0)

    def lower(self):
        return self.arm.animate.set_value(0.0)


def pair(scene, y=0.6, dx=2.4, h=1.3):
    """You on the left, me on the right, facing the middle (not yet shown)."""
    from theme import ACCENT, SECOND
    you = Speaker(scene, ACCENT, at=[-dx, y, 0], h=h, aim=[dx, y + 0.4 * h, 0])
    me = Speaker(scene, SECOND, at=[dx, y, 0], h=h, aim=[-dx, y + 0.4 * h, 0])
    return you, me


def badge_ask(world, colour, amount):
    """A "?" beside a picture's corner marker (`World.badge_xy`): the observer
    whose picture it is, asking. `amount` is a tracker (0..1); it follows the
    marker when the picture moves."""
    q = MathTex("?", color=colour).scale(0.9)

    def draw():
        a = amount.get_value() * world.badge_on.get_value() * world.alpha.get_value()
        if a < 0.01:
            return VGroup()
        return q.copy().move_to(np.array(world.badge_xy) + RIGHT * 0.42 + UP * 0.32).set_opacity(a)
    return always_redraw(draw)
