"""The channel's visual brand standard (Physical Intuition).

Carried forward from the earlier videos; each project keeps its own copy
(with `assets/vignette.png`), so each stays self-contained. `ZoomScene` is
the base of every scene here.

The *visual* rules that use these constants live in the channel's style
notes, not here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from manim import *
from manim.utils.iterables import list_update

ASSETS_DIR = Path(__file__).parent / "assets"
VIGNETTE_PATH = ASSETS_DIR / "vignette.png"

# ---------------------------------------------------------------------------
# Palette — never pure black/white; exactly one ACCENT live on screen at a
# time, everything else MUTED. SECOND is the default/recurring element
# (e.g. field lines); ACCENT is reserved for the one thing to look at.
# ---------------------------------------------------------------------------

BG = "#12131A"
FG = "#E8E6E3"
ACCENT = "#FF6B4A"
SECOND = "#4AC5FF"
THIRD = "#5EDB8A"     # the total force: the green beside ACCENT and SECOND
MUTED = "#6B7080"
LIGHT = "#FFD166"     # light, and only light (this video)

# ---------------------------------------------------------------------------
# Fonts — Barlow for Text(), default LaTeX (Computer Modern) for MathTex/Tex.
#
# Pango sees "Barlow" as a single family with weight faces (not separate
# family names per weight), so pass font=FONT + weight=FONT_WEIGHT_* rather
# than baking the weight into the family string.
#
# Part 1 also declared FONT_NUMERIC = "DIN Alternate" as an accent face for
# numeric callouts and then never used it once in sixteen minutes. Dropped
# rather than carried forward as a third face nobody reaches for; if a
# numeric readout ever genuinely needs its own face, add it back with the
# scene that needs it.
# ---------------------------------------------------------------------------

FONT = "Barlow"

FONT_WEIGHT_TITLE = "SEMIBOLD"
FONT_WEIGHT_LABEL = "MEDIUM"
FONT_WEIGHT_BODY = "NORMAL"

# ---------------------------------------------------------------------------
# Type floor — set by the phone, not by taste
# ---------------------------------------------------------------------------
#
# Manim's frame is 8 local units tall. A `Text(...)` in this font has a cap
# height of about 0.4785 * scale, so:
#
#     scale 0.50 -> 0.239 units -> 2.99% of frame -> 32 px at 1080p
#     scale 0.42 -> 0.201 units -> 2.51%          -> 27 px
#     scale 0.32 -> 0.153 units -> 1.91%          -> 21 px
#
# This channel is watched on YouTube, and a large share of that is on a
# phone. Fullscreen landscape on a phone puts the frame at roughly 390 pt
# tall, so 32 px at 1080p arrives as about 11.6 pt — readable. 21 px
# arrives as 7.5 pt, which is not, and in portrait with letterboxing it is
# nearer 4 pt.
#
# The rule matters most for the smallest type, because of *what* tends to
# be set small here: the honesty notes ("drift drawn at 0.6c — a real one
# is 1e-12 c"). Those exist so the viewer is not misled by a deliberately
# false drawn quantity. A disclaimer that cannot be read is worse than
# none, because the scene takes credit for having made it.
#
# So: **no text in a scene is smaller than TEXT_SCALE_MIN.**
TEXT_SCALE_MIN = 0.50

# ---------------------------------------------------------------------------
# Pacing — Manim's animation defaults read slightly fast for physics content.
# Pass these explicitly rather than relying on the library default. These
# four anchor the full timing grammar.
# ---------------------------------------------------------------------------

RUN_TIME = 1.35        # a typical Create/Transform
RUN_TIME_SLOW = 1.8    # a transform that needs to be read, not just seen
BEAT_PAUSE = 1.0       # self.wait() after a conceptual beat lands
LONG_PAUSE = 2.0       # after something the viewer needs to sit with


class BrandScene(Scene):  # a fixed camera; most scenes want ZoomScene below
    """Base class for every scene in this project.

    Sets the background color and vignette once, consistently. This does
    NOT rely on Manim's `background_image` config key: CairoRenderer
    instantiates `Camera()` with no arguments (see
    site-packages/manim/renderer/cairo_renderer.py), so that config value
    is silently ignored in this Manim version. Adding the vignette as a
    real ImageMobject is renderer-agnostic and actually works.
    """

    def setup(self) -> None:
        self.camera.background_color = BG
        if VIGNETTE_PATH.exists():
            bg = ImageMobject(str(VIGNETTE_PATH))
            bg.stretch_to_fit_width(config.frame_width)
            bg.stretch_to_fit_height(config.frame_height)
            bg.set_z_index(-1000)
            self.add(bg)


class ZoomScene(MovingCameraScene):
    """The scene base: BrandScene with a camera that can zoom and pan.

    The vignette rides with the frame (stretched to it every frame), so a
    zoom never reveals its edge or magnifies its grain. Magnetism used this
    for every scene; part 1's "the camera never moves" rule was retired
    there (zooms and view turns are fine as their own gesture, never during
    a physics claim that depends on scale)."""

    def setup(self):
        MovingCameraScene.setup(self)
        self.camera.background_color = BG
        import os
        if os.environ.get("OVERLAP_LOG"):
            # every half second of the scene: a drawn line through a label,
            # or two labels on each other, logged with the time
            self._ov = dict(next=0.0, hits=[])
            self.add_updater(lambda dt: _overlap_probe(self))
        if VIGNETTE_PATH.exists():
            bg = ImageMobject(str(VIGNETTE_PATH))
            fr = self.camera.frame
            bg.stretch_to_fit_width(fr.width).stretch_to_fit_height(fr.height)
            bg.set_z_index(-1000)

            def follow(m):
                m.stretch_to_fit_width(fr.width)
                m.stretch_to_fit_height(fr.height)
                m.move_to(fr.get_center())
            bg.add_updater(follow)
            self.add(bg)

    def play(self, *args, **kwargs):
        # A scene that opens straight on an animation draws its first frames
        # with stale fills (the train's bogies see-through at the
        # section seams); one held frame first draws them right.
        if not getattr(self, "_opened", False):
            self._opened = True
            if self.renderer.time == 0:
                self.wait(1 / config.frame_rate)
        super().play(*args, **kwargs)

    def get_moving_and_static_mobjects(self, animations):
        # Manim freezes the moving mobjects as a flat family list
        # when an animation starts and redraws that list every frame. A picture
        # rebuilt every frame (stage3d's World, always_redraw) changes shape
        # while the animation runs, its old entries then point into other parts
        # of the picture, and pieces are drawn out of order: during section 1's
        # train fade-in the bogies covered the near wall's bottom edge, and
        # snapped behind it when the next animation began. Hand the renderer
        # the moving top-level mobjects instead, flattened fresh each frame
        # (a moving piece of a still mobject is kept as it was).
        moving, static = super().get_moving_and_static_mobjects(animations)
        ids = {id(m) for m in moving}
        roots = []
        for top in list_update(self.mobjects, self.foreground_mobjects):
            if id(top) in ids:
                roots.append(top)
            else:
                roots.extend(m for m in top.get_family() if id(m) in ids)
        return roots, static


def make_vignette(path: Path = VIGNETTE_PATH, w: int = 1920, h: int = 1080,
                  lift: float = 20.0, strength: float = 1.0) -> None:
    """Regenerate the background vignette: flat BG with a very soft radial
    lift toward the center. Only needs re-running if BG changes.

    The lift spans only ~20 of 256 levels, so a naive quantise to 8-bit
    lands every pixel on one of ~20 values and the gradient shows up as
    visible concentric rings — very obvious against a near-black frame on
    a big screen. Triangular-PDF dither (one LSB of zero-mean noise)
    breaks those contours into imperceptible grain. Do not remove it.
    """
    from PIL import Image

    def hex2rgb(hx: str) -> np.ndarray:
        hx = hx.lstrip("#")
        return np.array([int(hx[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)

    bg_rgb = hex2rgb(BG)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    cx, cy = w / 2, h / 2
    # normalise on the diagonal, so the falloff is a true circle softly
    # cropped by the frame rather than an ellipse whose edge runs parallel
    # to the frame border (which reads as a drawn shape, not as lighting)
    norm = np.hypot(w / 2, h / 2)
    d = np.clip(np.hypot(xx - cx, yy - cy) / norm, 0.0, 1.0)
    # cosine falloff: zero slope at both ends, so there's no bright seam at
    # the centre and no visible edge where the lift runs out
    t = strength * 0.5 * (1.0 + np.cos(np.pi * d))
    img = bg_rgb[None, None, :] + lift * t[..., None]

    rng = np.random.default_rng(7)
    dither = rng.random((h, w, 1)) - rng.random((h, w, 1))  # TPDF, +-1 LSB
    img = np.clip(img + dither, 0, 255)

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img.astype(np.uint8)).save(path)


if __name__ == "__main__":
    make_vignette()
    print(f"wrote {VIGNETTE_PATH}")


def faded(k):
    """An updater scaling a mobject's opacities by `k.get_value()`. It runs
    after the mobject's own redraw, so a live (`always_redraw`) mobject keeps
    moving while it fades; a piece it has already scaled keeps its original
    values, so a static mobject never compounds.

    Why not FadeIn/FadeOut: an animation suspends its mobject's updaters for
    its whole run time, so a moving picture freezes during the fade and
    jumps when it ends (the artifact this replaces)."""
    def upd(m):
        v = k.get_value()
        for sm in m.family_members_with_points():
            if not isinstance(sm, VMobject):
                continue
            for attr in ("fill_rgbas", "stroke_rgbas", "background_stroke_rgbas"):
                cur = getattr(sm, attr)
                mine = sm.__dict__.get("_fd_" + attr)
                base = mine[1] if mine is not None and mine[0] is cur else cur.copy()
                out = base.copy()
                out[:, 3] *= v
                setattr(sm, attr, out)
                sm.__dict__["_fd_" + attr] = (out, base)
    return upd


def unwrap(scene, *groups):
    """Take throwaway groups out of the scene's list, leaving their members
    where they are. `self.play(VGroup(a, b).animate...)` adds that VGroup to
    the scene; left there it keeps a and b drawn after they are removed one
    by one (TheMissingForce's arrows). `scene.remove(group)` is no cure: it
    removes the whole family, members included. Nor is dropping the group
    from the list: adding it took its members out of the list (and split any
    equation a lit glyph belongs to), so they would vanish with it (the S stage
    and the lit glyphs in TheEnergyEffect). The members take its place."""
    for g in groups:
        while g in scene.mobjects:
            i = scene.mobjects.index(g)
            rest = scene.mobjects[:i] + scene.mobjects[i + 1:]
            drawn = {id(m) for r in rest for m in r.get_family()}
            scene.mobjects[i:i + 1] = [m for m in g.submobjects if id(m) not in drawn]


def live_fade(scene, into=(), out=(), run_time=0.6, extra=(), rate_func=smooth):
    """Fade `into` in and `out` out while every one of them keeps updating
    (see `faded`). `extra` animations play alongside. Mobjects in `out` are
    removed afterwards; those in `into` stay, their fade updater dropped."""
    k_in, k_out = ValueTracker(0.0), ValueTracker(1.0)
    ups_in, ups_out = [], []
    for m in out:
        u = faded(k_out)
        m.add_updater(u)
        ups_out.append((m, u))
    for m in into:
        u = faded(k_in)
        m.add_updater(u)
        u(m)
        ups_in.append((m, u))
    scene.add(*[m for m in into if m not in scene.mobjects])
    scene.play(k_in.animate.set_value(1.0), k_out.animate.set_value(0.0), *extra,
               run_time=run_time, rate_func=rate_func)
    for m, u in ups_out:
        m.remove_updater(u)
    scene.remove(*out)
    for m, u in ups_in:
        m.remove_updater(u)


def live_indicate(scene, mob, run_time=1.0, scale_factor=1.2, color=None):
    """Indicate for a live mobject: a scale pulse (and colour, if given)
    applied after each redraw, so the mobject keeps moving under it."""
    k = ValueTracker(0.0)

    def upd(m):
        a = k.get_value()
        if a <= 1e-4:
            return
        c = m.get_center()
        m.scale(1 + (scale_factor - 1) * a, about_point=c)
        if color is not None:
            for sm in m.family_members_with_points():
                sm.set_stroke(interpolate_color(sm.get_stroke_color(), color, a))
                sm.set_fill(interpolate_color(sm.get_fill_color(), color, a))
    mob.add_updater(upd)
    scene.play(k.animate(rate_func=there_and_back).set_value(1.0), run_time=run_time)
    mob.remove_updater(upd)


def hand_off(scene, keep, run_time=0.8, hold=0.4, extra=(), rate_func=smooth):
    """End a scene on the stage the next scene opens on (the last frame of a scene is the first frame of the next, unless the
    picture changes completely). Everything on screen that is not in `keep`
    fades out; the vignette stays. A group that holds a kept mobject is
    split: only its other parts fade. What fades keeps moving while it
    fades (`faded`): a frozen fade-out reads as a stall."""
    keep_ids = {id(f) for k in keep for f in k.get_family()}

    def strays(m):
        if id(m) in keep_ids:
            return []
        fam = {id(f) for f in m.get_family()}
        if not fam & keep_ids:
            return [m]
        return [s for sub in m.submobjects for s in strays(sub)]

    out = [s for m in scene.mobjects if not isinstance(m, ImageMobject)
           for s in strays(m)]
    if out or extra:
        live_fade(scene, out=out, run_time=run_time, extra=extra, rate_func=rate_func)
    if hold > 0:
        scene.wait(hold)


# --- overlap probe (OVERLAP_LOG=1) -------------
def _seg_hits_box(a, b, box):
    (x0, y0), (x1, y1) = box
    d = b - a
    t0, t1 = 0.0, 1.0
    for p_, q_ in ((-d[0], a[0] - x0), (d[0], x1 - a[0]), (-d[1], a[1] - y0), (d[1], y1 - a[1])):
        if abs(p_) < 1e-12:
            if q_ < 0:
                return False
            continue
        r = q_ / p_
        if p_ < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return False
    return True


def _overlap_probe(scene):
    st = scene._ov
    t = scene.renderer.time
    if t < st["next"]:
        return
    st["next"] = t + 0.5
    texts, strokes = [], []
    seen = set()
    # a full-frame veil dims everything drawn before it: what it covers is
    # judged at the opacity it shows through with
    tops = list(scene.mobjects)
    veil_op = [0.0] * len(tops)
    for i, m in enumerate(tops):
        if (isinstance(m, VMobject) and m.width >= 14 and m.height >= 7.5
                and m.get_stroke_width() == 0):
            veil_op[i] = m.get_fill_opacity()
    through = [1.0] * len(tops)
    f = 1.0
    for i in range(len(tops) - 1, -1, -1):
        through[i] = f
        f *= 1.0 - veil_op[i]

    def walk(m, k):
        if id(m) in seen or getattr(m, "probe_ok", False):
            return
        seen.add(id(m))
        if isinstance(m, (SingleStringMathTex, Text, MarkupText)):
            op = max((sm.get_fill_opacity() for sm in m.get_family() if len(sm.points)), default=0.0)
            if op * k > 0.3 and m.width > 0.05:
                texts.append(m)
            return
        if isinstance(m, VMobject) and len(m.points) >= 4:
            w = m.get_stroke_width()
            if 1.5 <= w <= 10 and m.get_stroke_opacity() * k > 0.3:
                strokes.append(m)
        for sm in m.submobjects:
            walk(sm, k)
    for m, k in zip(tops, through):
        walk(m, k)
    boxes = []
    for m in texts:
        c, hw, hh = m.get_center(), 0.36 * m.width, 0.32 * m.height    # the glyphs' core
        boxes.append((m, ((c[0] - hw, c[1] - hh), (c[0] + hw, c[1] + hh))))
    out = []
    for m, box in boxes:
        name = getattr(m, "tex_string", None) or getattr(m, "text", "?")
        for s_ in strokes:
            pts = s_.points
            anchors = np.concatenate([pts[0::4], pts[3::4][-1:]])
            hit = any(_seg_hits_box(anchors[i], anchors[i + 1], box) for i in range(len(anchors) - 1))
            if hit:
                out.append(f"line through {name!r}")
                break
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (a0, a1), (b0, b1) = boxes[i][1], boxes[j][1]
            if a0[0] < b1[0] and b0[0] < a1[0] and a0[1] < b1[1] and b0[1] < a1[1]:
                n1 = getattr(boxes[i][0], "tex_string", "?"); n2 = getattr(boxes[j][0], "tex_string", "?")
                if n1 in n2 or n2 in n1:
                    continue                  # a label and its own part
                out.append(f"labels {n1!r} / {n2!r}")
    for o in out:
        print(f"OVERLAP {t:7.2f} {o}", flush=True)
