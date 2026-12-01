"""The 2.5D world: a pinhole camera over the train stage.

World coordinates: x along the track (the direction of motion), y up, z
toward the viewer. The track's middle is z = 0; the train's walls are at
z = +-W; the platform, where the track's observer stands, is in front of
the track (z > 0).

Why a real perspective camera, and why lengths stay fair. The camera
never yaws while anything is measured: it looks at the stage straight on,
only tilted down (a rotation about the x axis). Then every line along x
keeps one depth from the camera, so it is drawn at one uniform scale:
lengths along the motion compare correctly within any one depth (the
train's near wall and the marks on the near edge of the track bed are at
the same depth, z = W). Depth costs only the comparison of things at
different depths, which the video never asks for. Yaw is for establishing
shots only. Rejected: the oblique projection of `view.py` (no parallax, so
a riding camera and a standing one look alike apart from what slides).

Cairo has no depth buffer: everything is drawn far to near, in the order
the composer adds it (`Stage.draw`).

Billboards (people, dials, glows) face the camera and are scaled by their
depth, so they shrink with distance like everything else.
"""

from __future__ import annotations

import math

import numpy as np
from manim import (VGroup, VMobject, Line, Circle, Dot, Polygon, RoundedRectangle,
                   AnnularSector, ManimColor, interpolate_color, ORIGIN, UP, DOWN, RIGHT, PI, TAU,
                   WHITE, Arrow, MathTex, LineJointType)

from theme import ACCENT, BG, FG, LIGHT, MUTED, SECOND

# --- the stage's geometry ---------------------------------------------------
Y_TRACK = -1.7            # top of the track bed
W = 0.8                   # half the train's width; also the track bed's half width
RAIL = 0.48               # the rails, at z = +-RAIL
Y_FLOOR = Y_TRACK + 0.42
CAR_H = 1.9
Y_MID = Y_FLOOR + CAR_H / 2
PLAT_Z0, PLAT_Z1 = 1.7, 4.4     # the platform, in front of the track
Y_PLAT = Y_TRACK + 0.2
SLEEPER = 1.25          # the track's divisions (section 2 numbers them; D = 7.5 is six)


class Cam:
    """A pinhole camera. `target` is drawn at screen point `centre`; a
    plane through the target facing the camera is drawn at scale `zoom`."""

    def __init__(self, target, dist=14.0, yaw=0.0, elev=math.radians(18),
                 zoom=1.0, centre=(0.0, -0.3)):
        self.t = np.asarray(target, dtype=float)
        self.pos = self.t + dist * np.array([math.sin(yaw) * math.cos(elev),
                                             math.sin(elev),
                                             math.cos(yaw) * math.cos(elev)])
        fwd = self.t - self.pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        self.fwd, self.right, self.up = fwd, right, np.cross(right, fwd)
        self.f = zoom * dist
        self.c = np.array([centre[0], centre[1], 0.0])

    def depth(self, p):
        return float(np.dot(np.asarray(p, dtype=float) - self.pos, self.fwd))

    def scale(self, p):
        """Screen units per world unit at the depth of p (for billboards)."""
        return self.f / max(self.depth(p), 0.3)

    NEAR = 0.15         # nothing closer than this to the camera is drawn

    def __call__(self, p):
        d = np.asarray(p, dtype=float) - self.pos
        z = max(float(np.dot(d, self.fwd)), self.NEAR)
        return self.c + self.f / z * np.array([np.dot(d, self.right), np.dot(d, self.up), 0.0])

    def sees(self, p):
        """Whether p is in front of the camera (the camera may be inside
        the train: the near wall is then behind it)."""
        return self.depth(p) > self.NEAR

    def clip(self, a, b):
        """The part of the segment a-b in front of the camera, or None."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        da, db = self.depth(a) - self.NEAR, self.depth(b) - self.NEAR
        if da <= 0 and db <= 0:
            return None
        if da < 0:
            a = a + (b - a) * (da / (da - db))
        elif db < 0:
            b = b + (a - b) * (db / (db - da))
        return a, b

    def clip_poly(self, pts):
        """A polygon cut to the part in front of the camera (Sutherland-Hodgman)."""
        out = []
        pts = [np.asarray(p, dtype=float) for p in pts]
        n = len(pts)
        for i in range(n):
            p, q = pts[i], pts[(i + 1) % n]
            dp, dq = self.depth(p) - self.NEAR, self.depth(q) - self.NEAR
            if dp > 0:
                out.append(p)
            if (dp > 0) != (dq > 0):
                out.append(p + (q - p) * (dp / (dp - dq)))
        return out


def edge_dim(pt, half=7.4, power=4):
    """1 in the middle of the frame, fading toward the sides, so the eye
    stays on the train (as `stage.track` did)."""
    return float(np.clip(1.0 - (abs(pt[0]) / half) ** power, 0.0, 1.0))


# --- primitives -------------------------------------------------------------
def seg(cam, a, b, color, width=2.0, opacity=1.0, dim=False):
    cut = cam.clip(a, b)
    if cut is None:
        return VGroup()
    pa, pb = cam(cut[0]), cam(cut[1])
    if dim:
        opacity *= edge_dim(0.5 * (pa + pb))
    s = Line(pa, pb, color=color, stroke_width=width)
    return s.set_stroke(opacity=opacity)


def _frame_clip(pa, pb, hx=7.7, hy=4.4):
    """The part of the screen segment pa-pb inside the frame (a little
    beyond it), or None (Liang-Barsky)."""
    d = pb - pa
    t0, t1 = 0.0, 1.0
    for p_, q_ in ((-d[0], pa[0] + hx), (d[0], hx - pa[0]), (-d[1], pa[1] + hy), (d[1], hy - pa[1])):
        if abs(p_) < 1e-12:
            if q_ < 0:
                return None
            continue
        r = q_ / p_
        if p_ < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return None
    return pa + d * t0, pa + d * t1


def faded_seg(cam, a, b, color, width=2.0, opacity=1.0, stops=24):
    """A long line fading toward the frame's sides as one smooth gradient
    (the rails drawn as 24 pieces of constant opacity
    showed the fade as steps)."""
    cut = cam.clip(a, b)
    if cut is None:
        return VGroup()
    pa, pb = cam(cut[0]), cam(cut[1])
    # the stops are laid along the part of the line on screen (at the pole's eye-level view a rail passing near the camera
    # projected far past the frame, nearly all its stops fell outside, and the
    # rail went dark)
    vis = _frame_clip(pa, pb)
    if vis is None:
        return VGroup()
    pa, pb = vis
    ops = [opacity * edge_dim(pa + (pb - pa) * u) for u in np.linspace(0, 1, stops)]
    if max(ops) <= 0.004:
        return VGroup()
    s = Line(pa, pb, stroke_width=width)
    return s.set_stroke(color=[color] * stops, opacity=ops)


def quad(cam, pts, color, width=2.0, opacity=1.0, fill=None, fill_opacity=0.0):
    pts = cam.clip_poly(pts)
    if len(pts) < 3:
        return VGroup()
    poly = Polygon(*[cam(p) for p in pts], color=color, stroke_width=width)
    poly.set_stroke(opacity=opacity)
    poly.set_fill(fill or color, fill_opacity)
    # round joins: a face seen nearly edge-on is a thin sliver on
    # screen, and a mitred thick stroke shot spikes out of its sharp corners
    # (the lit end wall poked up above the roof)
    poly.joint_type = LineJointType.ROUND
    return poly


def glow(at, colour, r, strength=1.0, layers=12):
    """A soft disc of light on screen (stacked translucent dots)."""
    return VGroup(*[
        Dot(at, radius=r * ((k + 1) / layers) ** 1.3, color=colour,
            fill_opacity=min(1.0, 0.5 * strength / layers))
        for k in reversed(range(layers))])


def person(cam, foot, colour, h=1.05, here=0.0, ground=0.0):
    """A standing figure, facing the camera. A billboard at `foot`, scaled
    with its depth. `here` (0..1): a soft pool of its colour at its feet,
    the quiet "you are here" of the observer whose picture we are in.
    `ground`: a faint contact patch, for someone standing on the ground by
    the track (no platform)."""
    if not cam.sees(foot):
        return VGroup(VGroup(), VGroup())
    s = cam.scale(foot) * h
    base = cam(foot)
    pool = VGroup()
    if ground > 0.01:              # a small, tight patch: standing, not "here"
        for j in range(5):
            a = (j + 1) / 5
            e = Circle(radius=1, color=colour, stroke_width=0).set_fill(colour, 0.07 * ground)
            pool.add(e.stretch(0.26 * s * a, 0).stretch(0.05 * s * a, 1).move_to(base))
    if here > 0.01:
        for j in range(10):
            a = (j + 1) / 10
            e = Circle(radius=1, color=colour, stroke_width=0).set_fill(colour, 0.055 * here)
            pool.add(e.stretch(0.55 * s * a ** 0.8, 0).stretch(0.13 * s * a ** 0.8, 1)
                     .move_to(base))
    body = RoundedRectangle(width=0.30 * s, height=0.40 * s, corner_radius=0.12 * s,
                            color=colour, stroke_width=0).set_fill(colour, 0.92)
    body.move_to(base + UP * 0.62 * s)
    head = Circle(radius=0.105 * s, color=colour, stroke_width=0).set_fill(colour, 0.92)
    head.move_to(base + UP * 0.94 * s)
    legs = VGroup(*[Line(base + UP * 0.45 * s + RIGHT * dx * s, base + RIGHT * dx * 1.2 * s,
                         color=colour, stroke_width=max(1.0, 9 * s / 1.0) * 0.9)
                    for dx in (-0.07, 0.07)])
    shade = body.copy().set_fill(BG, 0).set_stroke(colour, width=14 * s / 1.0, opacity=0.10)
    return VGroup(pool, shade, legs, body, head)


def person_icon(colour, h=0.62, at=ORIGIN, opacity=1.0):
    """The observer's figure as a flat icon on the screen: whose picture
    this is (the corner marker)."""
    body = RoundedRectangle(width=0.30 * h, height=0.40 * h, corner_radius=0.12 * h,
                            color=colour, stroke_width=0).set_fill(colour, opacity)
    body.move_to(at + UP * 0.12 * h)
    head = Circle(radius=0.105 * h, color=colour, stroke_width=0).set_fill(colour, opacity)
    head.move_to(at + UP * 0.44 * h)
    legs = VGroup(*[Line(at + DOWN * 0.05 * h + RIGHT * dx * h, at + DOWN * 0.5 * h + RIGHT * dx * 1.2 * h,
                         color=colour, stroke_width=5).set_stroke(opacity=opacity)
                    for dx in (-0.07, 0.07)])
    return VGroup(legs, body, head)


def dial(cam, at, reading, colour, r=0.34):
    """A clock face toward the camera (as `stage.clock`): rim and swept
    wedge in its observer's colour, hand in FG. `reading` in turns."""
    if not cam.sees(at):
        return VGroup()
    k = cam.scale(at)
    rr = r * k
    c = cam(at)
    rim = Circle(radius=rr, color=colour, stroke_width=3.2 * min(k, 1.4)).set_fill(BG, 1)
    rim.move_to(c)
    parts = [rim.copy().set_fill(opacity=0).set_stroke(width=12 * k, opacity=0.13), rim]
    if abs(reading) > 1e-3:
        parts.append(AnnularSector(inner_radius=0, outer_radius=rr * 0.8, start_angle=PI / 2,
                                   angle=-reading * TAU, color=colour, fill_opacity=0.45,
                                   stroke_width=0).move_arc_center_to(c))
    ticks = VGroup(*[Line(c + UP * rr * 0.8, c + UP * rr * 0.95, stroke_width=1.5, color=MUTED)
                     .rotate(-j * TAU / 12, about_point=c) for j in range(12)])
    hand = Line(c, c + UP * rr * 0.76, stroke_width=3.2 * min(k, 1.4), color=FG)
    hand.rotate(-reading * TAU, about_point=c)
    return VGroup(*parts, ticks, hand, Dot(c, radius=0.03 * k, color=FG))


def track(cam, ground, x0, x1, spacing=SLEEPER):
    """The track as one solid body, the train's equal:
    a bed with its top and front faces filled, two rails, and the sleepers
    as its divisions, the way the windows divide the train. `ground` is
    where the ground's origin is (it slides when the camera rides).
    Rejected: the bed as a bundle of edge lines plus ground lines behind it,
    which read as many loose lines rather than one thing.
    Lines only: the
    two filled faces (top 0.10, front 0.24) read as stacked blue bands beside
    the train; without them the track is a quiet ruler under the action.
    One strong line, the rest quiet, as the train is drawn: the near rail carries the track; far rail and
    sleepers recede; the bed's two edge lines are gone with its faces."""
    out = VGroup()
    k0 = math.ceil((x0 - ground) / spacing)
    k1 = math.floor((x1 - ground) / spacing)
    for k in range(k0, k1 + 1):
        x = ground + k * spacing
        out.add(seg(cam, (x, Y_TRACK, -W + 0.06), (x, Y_TRACK, W - 0.06), SECOND, 2.0, 0.5,
                    dim=True))
    for z, op, sw in ((-RAIL, 0.5, 2.0), (RAIL, 0.95, 3.6)):
        out.add(faded_seg(cam, (x0, Y_TRACK + 0.06, z), (x1, Y_TRACK + 0.06, z), SECOND, sw, op))
    return out


def platform(cam, ground, x0, x1, tile=2.5, floor=-3.1):
    """Nothing: the kerb's two faces, beside the track
    bed's, read as three blues sliding against each other whenever the camera
    moved, and its width was refitted to the frame every frame. The track's
    observers now stand on the ground beside the track, a faint patch at
    their feet. The old kerb is `kerb` below, kept for reference."""
    return VGroup()


def track_mark(cam, x, age=None):
    """A mark the event left on the near edge of the track bed: white,
    the colour of what everyone agrees on. Stamped bright, then settled."""
    k = 0.0 if age is None else float(np.clip(1.0 - age / 0.45, 0.0, 1.0))
    top, foot = (x, Y_TRACK + 0.05, W), (x, Y_TRACK - 0.36 - 0.25 * k, W)
    out = VGroup()
    if not cam.sees(foot):
        return out
    if k > 0.01:
        out.add(glow(cam(foot), FG, r=0.45 * cam.scale(foot), strength=1.2 * k))
    out.add(seg(cam, top, foot, FG, 7 + 3 * k),
            Dot(cam(foot), radius=(0.105 + 0.05 * k) * cam.scale(foot), color=FG))
    return out


def flash_mark(cam, x, opacity=1.0, age=None):
    """Where the lamp flashed, on the near edge of the track bed (so it is
    clear from where to where c T_r, f run): gold, the light's colour, a pin like the arrivals'
    marks, stamped bright as the lamp flashes, then settled."""
    k = 0.0 if age is None else float(np.clip(1.0 - age / 0.45, 0.0, 1.0))
    top, foot = (x, Y_TRACK + 0.05, W), (x, Y_TRACK - 0.30 - 0.2 * k, W)
    out = VGroup()
    if opacity < 0.01 or not cam.sees(foot):
        return out
    if k > 0.01:
        out.add(glow(cam(foot), LIGHT, r=0.45 * cam.scale(foot), strength=1.2 * k * opacity))
    out.add(seg(cam, top, foot, LIGHT, 5 + 3 * k, opacity),
            Polygon(*[cam(foot) + 0.11 * cam.scale(foot) * d for d in (UP, RIGHT, DOWN, -RIGHT)],
                    stroke_width=0).set_fill(LIGHT, opacity))
    return out


L_REST = 6.0              # the train's own length (its wheels are round at it)
ROOF_LIT = interpolate_color(ManimColor(ACCENT), ManimColor(WHITE), 0.45)


class Train:
    """The train as a glass box: you can see the lamp, the light and the
    passenger inside. Its back wall, floor and roof are faint; the near wall
    carries the outline and the windows. `xc` is its middle, `L` its
    length in the picture being drawn."""

    def __init__(self, cam, xc, L, walls=1.0, inner=0.0):
        self.cam, self.xc, self.L = cam, xc, L
        self.x0, self.x1 = xc - L / 2, xc + L / 2
        # walls < 1: the walls and roof fade, a flatcar with its floor,
        # wheels, passenger and lamp is left (section 1's light from a moving
        # source). inner > 0: seen from inside, facing the far wall, which is
        # drawn solid so nothing outside shows (no experiment inside tells
        # you that you are moving)
        self.walls, self.inner = walls, inner

    def _w(self, m):
        a = self.walls
        if a > 0.99:
            return m
        if a < 0.01:
            return VGroup()
        for sm in m.family_members_with_points():
            sm.set_fill(opacity=sm.get_fill_opacity() * a, family=False)
            sm.set_stroke(opacity=sm.get_stroke_opacity() * a, family=False)
        return m

    def back(self):
        cam, x0, x1 = self.cam, self.x0, self.x1
        yb, yt = Y_FLOOR, Y_FLOOR + CAR_H
        out = VGroup()
        # a very short train (section 1's length knob) has no room for wheels
        wa = float(np.clip((self.L - 1.0) / 2.0, 0.0, 1.0))
        # the far side's bogies and wheels, on the far rail, quiet like the
        # far wall (the train should stand on both rails)
        for xa, xb in ((x0 + 0.12 * self.L, x0 + 0.32 * self.L),
                       (x1 - 0.32 * self.L, x1 - 0.12 * self.L)):
            out.add(quad(cam, [(xa, Y_TRACK + 0.2, -W * 0.8), (xb, Y_TRACK + 0.2, -W * 0.8),
                               (xb, yb, -W * 0.8), (xa, yb, -W * 0.8)], ACCENT, 1.4, 0.2,
                         fill=BG, fill_opacity=0.5))
            if wa > 0.01:
                for xw in (xa + 0.25 * (xb - xa), xb - 0.25 * (xb - xa)):
                    out.add(self.wheel(xw, wa, far=True))
        for xa, xb in ((x0 + 0.12 * self.L, x0 + 0.32 * self.L),
                       (x1 - 0.32 * self.L, x1 - 0.12 * self.L)):      # bogies
            out.add(quad(cam, [(xa, Y_TRACK + 0.2, W * 0.8), (xb, Y_TRACK + 0.2, W * 0.8),
                               (xb, yb, W * 0.8), (xa, yb, W * 0.8)], ACCENT, 2.2, 0.8,
                         fill=BG, fill_opacity=1.0))
            if wa > 0.01:
                for xw in (xa + 0.25 * (xb - xa), xb - 0.25 * (xb - xa)):
                    out.add(self.wheel(xw, wa))
        far = [(x0, yb, -W), (x1, yb, -W), (x1, yt, -W), (x0, yt, -W)]
        floor = [(x0, yb, -W), (x1, yb, -W), (x1, yb, W), (x0, yb, W)]
        out.add(self._w(quad(cam, far, ACCENT, 1.6, 0.35, fill_opacity=0.05)))
        if self.inner > 0.01:
            solid = interpolate_color(ManimColor(BG), ManimColor(ACCENT), 0.16)
            out.add(self._w(quad(cam, far, solid, 0, 0.0, fill=solid, fill_opacity=self.inner)))
            out.add(quad(cam, floor, solid, 0, 0.0, fill=interpolate_color(
                ManimColor(BG), ManimColor(ACCENT), 0.22), fill_opacity=self.inner))
        out.add(quad(cam, floor, ACCENT, 1.4, 0.4, fill_opacity=0.10))
        return out

    def wheel(self, xw, opacity=1.0, far=False):
        """A wheel standing on the rail, on the near side (far=True: the far
        side, drawn quiet). Its width along
        the track goes with the train's length (L_REST at rest), like the
        windows: a train shorter in a picture has its wheels shorter too."""
        r, z = 0.19, (-W if far else W) * 0.82
        line = 0.2 if far else 1.0
        rx = r * self.L / L_REST
        c = (xw, Y_TRACK + r, z)
        rim = [self.cam((xw + rx * math.cos(a), Y_TRACK + r + r * math.sin(a), z))
               for a in np.linspace(0, TAU, 33)]
        hub = [self.cam((xw + 0.32 * rx * math.cos(a), Y_TRACK + r + 0.32 * r * math.sin(a), z))
               for a in np.linspace(0, TAU, 17)]
        return VGroup(Polygon(*rim, color=ACCENT, stroke_width=1.4 if far else 2.2)
                      .set_fill(BG, 1.0).set_stroke(opacity=line * opacity)
                      .set_fill(opacity=(0.5 if far else 1.0) * opacity),
                      Polygon(*hub, stroke_width=0).set_fill(ACCENT, 0.8 * line * opacity))

    def end(self, x, lit=0.0):
        """An end wall, lit gold when the light reaches it."""
        yb, yt = Y_FLOOR, Y_FLOOR + CAR_H
        pts = [(x, yb, -W), (x, yb, W), (x, yt, W), (x, yt, -W)]
        if self.walls < 0.01:
            return VGroup()
        out = VGroup(quad(self.cam, pts, ACCENT, 2.4, 0.7, fill_opacity=0.06))
        if lit > 0.01:
            # the fill as a face, the gold rim as four separate edges: an
            # outline stroked as one closed path is joined at its corners, and
            # a face seen nearly edge-on mitred into a spike above the roof
            # (round joins were lost when the scene redraws)
            out.add(quad(self.cam, pts, LIGHT, 0, 0.0, fill=LIGHT, fill_opacity=0.35 * lit))
            for i in range(4):
                out.add(seg(self.cam, pts[i], pts[(i + 1) % 4], LIGHT, 6, lit))
            if self.cam.sees((x, Y_MID, 0)):
                out.add(glow(self.cam((x, Y_MID, 0)), LIGHT,
                             r=0.9 * self.cam.scale((x, Y_MID, 0)), strength=0.9 * lit))
        return self._w(out)

    def front(self):
        cam, x0, x1, L = self.cam, self.x0, self.x1, self.L
        yb, yt = Y_FLOOR, Y_FLOOR + CAR_H
        out = VGroup()
        # a camera passing through the near wall: the wall fades as the
        # camera comes close, so it never vanishes in one frame
        d = cam.pos[2] - W
        nf = 1.0 if (d > 1.2 or abs(cam.pos[0] - self.xc) > L / 2 + 1.0) else \
            float(np.clip(d / 1.2, 0.0, 1.0))
        roof = [(x0, yt, -W), (x1, yt, -W), (x1, yt, W), (x0, yt, W)]
        if self.inner > 0.01:          # inside: a ceiling, not the night above
            solid = interpolate_color(ManimColor(BG), ManimColor(ACCENT), 0.10)
            out.add(quad(cam, roof, solid, 0, 0.0, fill=solid, fill_opacity=self.inner))
        out.add(quad(cam, roof, ACCENT, 1.6, 0.45, fill_opacity=0.06))         # roof
        if nf < 0.01:
            return self._w(out)
        near = [(x0, yb, W), (x1, yb, W), (x1, yt, W), (x0, yt, W)]
        out.add(quad(cam, near, ACCENT, 14, 0.10 * nf))                         # halo
        out.add(quad(cam, near, ACCENT, 4.2, nf, fill_opacity=0.07 * nf))
        # the roof's near edge catches the light: the box reads as a body
        out.add(seg(cam, (x0, yt, W), (x1, yt, W), ROOF_LIT, 3.0, 0.9 * nf))
        for xm in np.linspace(x0, x1, 11)[1::2]:                                # windows
            w2 = 0.052 * L
            out.add(quad(cam, [(xm - w2, yt - 0.66, W), (xm + w2, yt - 0.66, W),
                               (xm + w2, yt - 0.28, W), (xm - w2, yt - 0.28, W)], ACCENT, 1.8,
                         0.5 * nf, fill_opacity=0.08 * nf))
        return self._w(out)


def window_wall(cam, x0, x1, xw0, xw1, yw0, yw1, opacity=1.0):
    """The train's near wall seen from inside: solid, with one window
    (xw0..xw1, yw0..yw1) to look out of. Drawn as the four pieces around
    the opening, so what is outside shows through it."""
    yb, yt = Y_FLOOR, Y_FLOOR + CAR_H
    fill = interpolate_color(ManimColor(BG), ManimColor(ACCENT), 0.13)
    out = VGroup()
    for (xa, xb, ya, yb_) in ((x0, x1, yb, yw0), (x0, x1, yw1, yt),
                              (x0, xw0, yw0, yw1), (xw1, x1, yw0, yw1)):
        out.add(quad(cam, [(xa, ya, W), (xb, ya, W), (xb, yb_, W), (xa, yb_, W)], fill, 0, 0.0,
                     fill=fill, fill_opacity=opacity))
    out.add(quad(cam, [(xw0, yw0, W), (xw1, yw0, W), (xw1, yw1, W), (xw0, yw1, W)], ACCENT, 3.0,
                 0.8 * opacity))
    return out


def lamp(cam, x, lit=0.0):
    at = (x, Y_MID, 0.0)
    if not cam.sees(at):
        return VGroup()
    k = cam.scale(at)
    out = VGroup()
    if lit > 0.01:
        out.add(glow(cam(at), LIGHT, r=(0.5 + 0.9 * lit) * k, strength=1.6 * lit))
    out.add(Circle(radius=0.1 * k, color=LIGHT, stroke_width=3.2)
            .set_fill(interpolate_color(ManimColor(BG), ManimColor(FG), lit), 1).move_to(cam(at)))
    return out


def lamp_stand(cam, x):
    """The lamp's post, from the floor up (a lamp needs something to sit on
    once the walls are gone)."""
    return seg(cam, (x, Y_FLOOR, 0.0), (x, Y_MID - 0.1, 0.0), ACCENT, 2.4, 0.6)


def photon(cam, x, heading, tail=1.5, opacity=1.0, n=14, clip=None):
    """Light running along the train's middle: a white-hot core in a gold
    glow, its tail thinning out behind it. `clip` = (lo, hi): the tail is
    not drawn outside it (it starts at the lamp)."""
    at = np.array([x, Y_MID, 0.0])
    out = VGroup()
    if not cam.sees(at):
        return out
    k = cam.scale(at)
    for j in range(n):
        xa, xb = x - heading * tail * (j + 1) / n, x - heading * tail * j / n
        if clip is not None:
            lo, hi = clip
            xa, xb = float(np.clip(xa, lo, hi)), float(np.clip(xb, lo, hi))
            if abs(xb - xa) < 1e-4:
                continue
        out.add(seg(cam, (xa, Y_MID, 0), (xb, Y_MID, 0), LIGHT, 7 * (1 - j / n),
                    opacity * (1 - j / n) ** 1.5))
    out.add(glow(cam(at), LIGHT, r=0.6 * k, strength=1.3 * opacity),
            Dot(cam(at), radius=0.1 * k, color=LIGHT, fill_opacity=opacity),
            Dot(cam(at), radius=0.045 * k, color=FG, fill_opacity=opacity))
    return out


def car_sphere(cam, cx, R, x0, x1, opacity=1.0, n=161):
    """The flash's light inside the train (the sphere of
    the hook, now with walls to hit): its circle in the train's middle plane
    (z = 0) around the point it left, cut to the car's inside, between the
    end walls x0, x1 and between floor and roof. Once it has outgrown the
    car's height only its two ends are left, the fronts that run to the
    walls (where `photon` draws them), so the sphere and the two signals
    are one picture.

    Smooth where it is absorbed: each arc is cut at
    the exact crossing with a wall, the roof or the floor (bisected between
    samples, so it shortens continuously instead of in sample-sized steps),
    the circle is sampled finer as it grows (about 0.04 units a step), and
    an arc shorter than FADE_LEN fades with its length, so its last piece
    goes out instead of vanishing at once."""
    out = VGroup()
    if R <= 1e-3 or opacity < 0.01:
        return out
    ya, yb = Y_FLOOR + 0.03, Y_FLOOR + CAR_H - 0.03
    FADE_LEN = 0.35
    n = max(n, int(TAU * R / 0.04))

    def P(t):
        return (cx + R * math.cos(t), Y_MID + R * math.sin(t), 0.0)

    def inside(t):
        q = P(t)
        return x0 <= q[0] <= x1 and ya <= q[1] <= yb and cam.sees(q)

    def edge(t_in, t_out):
        for _ in range(14):
            m = 0.5 * (t_in + t_out)
            if inside(m):
                t_in = m
            else:
                t_out = m
        return t_in

    ts = np.linspace(0, TAU, n)
    ins = [inside(t) for t in ts]
    arcs, cur = [], None
    for i, t in enumerate(ts):
        if ins[i]:
            if cur is None:
                cur = [t if i == 0 else edge(t, ts[i - 1]), t]
            cur[1] = t
        elif cur is not None:
            cur[1] = edge(ts[i - 1], t)
            arcs.append(cur)
            cur = None
    if cur is not None:
        if arcs and arcs[0][0] == 0.0:          # the arc through angle 0: one piece
            arcs[0][0] = cur[0] - TAU
        else:
            arcs.append(cur)
    for a0, a1 in arcs:
        length = R * (a1 - a0)
        if length <= 1e-4:
            continue
        f = min(1.0, length / FADE_LEN)
        f = f * f * (3 - 2 * f)
        k = max(2, int((a1 - a0) / TAU * n) + 2)
        pts = [cam(P(t)) for t in np.linspace(a0, a1, k)]
        out.add(VMobject().set_points_as_corners(pts).set_stroke(LIGHT, 12, opacity=0.13 * opacity * f))
        out.add(VMobject().set_points_as_corners(pts).set_stroke(LIGHT, 2.6, opacity=0.9 * opacity * f))
    # where it lands: the light stays on the wall, roof or floor it reached
    # for a moment, fading over SOAK (world units of radius, about 0.3 s),
    # so the absorbed front soaks in instead of vanishing
    SOAK = 0.5
    edges = (((x0, ya), (x0, yb)), ((x1, ya), (x1, yb)), ((x0, yb), (x1, yb)), ((x0, ya), (x1, ya)))
    for (pa, pb) in edges:
        m = 48
        run, last = [], None
        for u in np.linspace(0.0, 1.0, m):
            q = (pa[0] + u * (pb[0] - pa[0]), pa[1] + u * (pb[1] - pa[1]), 0.0)
            age = R - math.hypot(q[0] - cx, q[1] - Y_MID)
            g = 0.0 if (age < 0 or age > SOAK or not cam.sees(q)) else (1 - age / SOAK) ** 2
            g = round(g * 8) / 8
            if g != last and run:
                if last and len(run) > 1:
                    out.add(VMobject().set_points_as_corners(run).set_stroke(LIGHT, 10, opacity=0.12 * opacity * last))
                    out.add(VMobject().set_points_as_corners(run).set_stroke(LIGHT, 2.6, opacity=0.8 * opacity * last))
                run = [run[-1]]
            run.append(cam(q))
            last = g
        if last and len(run) > 1:
            out.add(VMobject().set_points_as_corners(run).set_stroke(LIGHT, 10, opacity=0.12 * opacity * last))
            out.add(VMobject().set_points_as_corners(run).set_stroke(LIGHT, 2.6, opacity=0.8 * opacity * last))
    return out


def ghost_train(cam, xc, L, opacity=0.35):
    """The train's outline where it was at an earlier moment: the whole box
    as a wireframe, faint, no fill; the near face a little stronger. Rejected:
    the near face and the two end walls only, which
    left the box without its back and looked unfinished."""
    x0, x1 = xc - L / 2, xc + L / 2
    yb, yt = Y_FLOOR, Y_FLOOR + CAR_H
    out = VGroup()
    for z, op in ((-W, 0.55), (W, 1.0)):
        out.add(quad(cam, [(x0, yb, z), (x1, yb, z), (x1, yt, z), (x0, yt, z)], ACCENT,
                     2.2 if z > 0 else 1.4, op * opacity))
    for x in (x0, x1):
        for y in (yb, yt):
            out.add(seg(cam, (x, y, -W), (x, y, W), ACCENT, 1.4, 0.6 * opacity))
    return out


def track_arrow(cam, x_rear, length, colour, opacity=1.0):
    """The track's velocity in the train's picture, while that stands still
    (the train has its v in my picture's stills, so the
    track has one in yours): just over the near rail, behind the train,
    `length` world units backward. The mirror image of `v_arrow`."""
    y = Y_TRACK + 0.34
    a, b = (x_rear - 0.45, y, W), (x_rear - 0.45 - max(length, 0.05), y, W)
    if not (cam.sees(a) and cam.sees(b)) or opacity < 0.01:
        return VGroup()
    pa, pb = cam(a), cam(b)
    n = float(np.linalg.norm(pb - pa))
    ar = Arrow(pa, pb, buff=0, color=colour, stroke_width=5, tip_length=max(min(0.26, 0.45 * n), 0.06),
               max_stroke_width_to_length_ratio=40, max_tip_length_to_length_ratio=0.5)
    ar.tip.set_fill(colour, opacity=1.0)
    lab = MathTex("v", color=colour).scale(0.8)
    lab.next_to(ar, UP, 0.1)               # beside it, the far rail ran through it
    out = VGroup(ar, lab)
    for sm in out.family_members_with_points():
        sm.set_stroke(opacity=sm.get_stroke_opacity() * opacity, family=False)
        sm.set_fill(opacity=sm.get_fill_opacity() * opacity, family=False)
    return out


def v_arrow(cam, x_front, length, colour, label=True, opacity=1.0, y=None):
    """The train's velocity, for a picture where it cannot move (an arrow only where the motion cannot be shown by moving;
    gone again once it moves): from just ahead of its front wall, at
    mid-height on the near side, `length` world units forward."""
    y = Y_MID if y is None else y
    a, b = (x_front + 0.25, y, W), (x_front + 0.25 + max(length, 0.05), y, W)
    if not (cam.sees(a) and cam.sees(b)) or opacity < 0.01:
        return VGroup()
    pa, pb = cam(a), cam(b)
    tip = min(0.26, 0.45 * float(np.linalg.norm(pb - pa)))
    ar = Arrow(pa, pb, buff=0, color=colour, stroke_width=5, tip_length=max(tip, 0.06),
               max_stroke_width_to_length_ratio=40, max_tip_length_to_length_ratio=0.5)
    # Arrow(color=...) leaves its tip's fill at opacity 0 (Manim 0.21): the
    # head was not drawn at all
    ar.tip.set_fill(colour, opacity=1.0)
    out = VGroup(ar)
    if label:
        lab = MathTex("v", color=colour).scale(0.8)
        if float(np.linalg.norm(pb - pa)) < 0.7:
            # a short arrow (a small v) would put its label on the front
            # wall: it goes ahead of the tip instead
            lab.next_to(ar, RIGHT, 0.12)
        else:
            lab.next_to(ar, UP, 0.1)
        out.add(lab)
    for sm in out.family_members_with_points():
        sm.set_fill(opacity=sm.get_fill_opacity() * opacity, family=False)
        sm.set_stroke(opacity=sm.get_stroke_opacity() * opacity, family=False)
    return out


def bed_segment(cam, xa, xb, colour, lane=0, width=6.0, opacity=1.0):
    """A stretch along the track, drawn on the front face of the track bed
    (lane 0) or just below it (lane 1, 2): the light's way in gold, a wall's
    way in coral. At the marks' depth, so lengths compare exactly."""
    y = Y_TRACK - 0.1 - 0.2 * lane
    return VGroup(seg(cam, (xa, y, W), (xb, y, W), colour, width * 2.6, 0.18 * opacity),
                  seg(cam, (xa, y, W), (xb, y, W), colour, width, opacity))
