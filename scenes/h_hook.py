"""The intro: the video's question first, from the first frame.

"Here is a puzzle" opens the swoop, the lamp flashes on
"A lamp flashes"; "Put the two pictures together" stops the world and
slides my picture onto yours; "So which picture is right?" pushes in; from
"to slow clocks" the flash-forwards: short clips of later scenes, laid over
this render in the edit. The pictures, one by one:

  "A lamp flashes ..."         the camera swings down from far out onto the
                               train, riding along; the lamp flashes as it
                               lands, its light a sphere around the lamp
  "For someone riding ..."     the passenger appears; the lamp flashes again
  "But for someone standing"   the picture moves down, the track's picture
                               comes in above (we stand with a track
                               observer); both observers in both pictures;
                               the lamp flashes in both at once: above, the
                               light stays round the spot, the lamp drives on
  "Light moves at the same     the flash once more in both
   speed for both of them"
  "So how can both of them     the world stops; my picture slides down onto
   be right?"                  yours: two spheres, two centres
  "Answering that one          the camera pushes in on the two spheres
   question"
  "to slow clocks" ...         the flash-forwards (laid over in the edit);
                               under them the picture fades to the empty background, which
                               the last clip fades back to on "let's
                               pretend we know nothing"; section 1 builds
                               its picture up from there

This is section 1's question (S1Light ends on the same two spheres): the
hook asks it, the video answers it with the light cone (S3Answer). It
does not give away section 2's answer (the rear wall first).

Physics as in S1Light: light at C = 1.6, the lamp at 0.6 c,
so the sphere's centre and the lamp visibly part in the track's picture;
each picture's light is at c around its own observer's centre.

Rejected: the train simply riding along (a slow start); a run of small
results with no one question.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from manim import *

import sfx
import speakers
import world as w
from narration import Cues
from stage3d import World, C, OBS_D
from theme import ZoomScene
from s1_same_time import _sphere_in, LIGHT_PANES, LIGHT_SPLIT, LIGHT_FULL, light_band

SPD = 0.6 * C                               # 0.6 c, the speed section 1 names on screen


class Intro(ZoomScene):
    def construct(self):
        cue = Cues(self, "Here is a puzzle")
        PT, PB, PZ, PE = LIGHT_PANES
        line = [2.5 + OBS_D * k for k in range(-4, 14)]
        bot = World(self, obs=(), riding=True, spd=SPD, x=0.0, zoom=0.85, elev=58.0, dist=34.0,
                    yaw=52.0, lamp=True, t0=cue.t0)
        bot.badge_on.set_value(0.0)
        bot.obs = line
        bot.walls.set_value(0.0)              # a flatcar: the sphere unhindered, as in S1Light

        # the light: one clock for both pictures
        sclk, srate = [0.0], ValueTracker(1.0)
        self.add_updater(lambda dt: sclk.__setitem__(0, sclk[0] + srate.get_value() * dt))
        flashes = []
        glow = {}
        sph = ValueTracker(1.0)
        light_band(bot, *LIGHT_FULL)          # one picture: its light runs to the frame's edges

        def light_layer(world, centred_on_lamp):
            def f(k):
                out = VGroup()
                cy = world.cy.get_value()
                g = glow[id(world)].get_value()
                for born, xg in flashes:
                    R = C * (sclk[0] - born)
                    if R > 0:
                        cx = world.X.get_value() if centred_on_lamp else xg
                        out.add(_sphere_in(k, cx, R, sph.get_value(), world.band[0].get_value(),
                                           world.band[1].get_value(), g=g))
                return out
            return f

        def lamp_flash(world):
            def f(k):
                if not flashes:
                    return VGroup()
                age = sclk[0] - flashes[-1][0]
                lit = math.exp(-age / 0.35) if age >= 0 else 0.0
                return w.lamp(k, world.X.get_value(), lit) if lit > 0.02 else VGroup()
            return f

        def flash():
            flashes.append((sclk[0], bot.X.get_value()))
            del flashes[:-2]
            sfx.hit("flash", pan=sfx.pan_of(bot.cam(), (bot.X.get_value(), w.Y_MID, 0.0)))

        def at(t):
            if t - self.time > 0.04:
                self.wait(t - self.time)

        glow[id(bot)] = ValueTracker(0.0)
        bot.under.append(light_layer(bot, True))
        bot.over.append(lamp_flash(bot))

        # from far out, down onto the train, riding along; the flash as it lands
        self.play(bot.yaw.animate.set_value(0.0), bot.elev.animate.set_value(15.0),
                  bot.dist.animate.set_value(12.5), bot.zoom.animate.set_value(1.1),
                  run_time=max(1.6, min(2.6, cue.peek("A lamp flashes") + 0.3 - self.time)),
                  rate_func=rate_functions.ease_out_cubic)
        at(cue.peek("A lamp flashes") + 0.3)
        flash()

        # the passenger
        cue("For someone riding on the train")
        self.play(bot.fig_tn.animate.set_value(1.0), bot.me_tn.animate.set_value(1.0), run_time=0.6)
        at(cue.peek("its light spreads out evenly") + 0.2)
        flash()

        # the track's picture comes in above; we stand with the observer the
        # lamp is about to pass
        cue("But for someone standing next to the track")
        t2 = cue.peek("the very same light") + 0.35
        x2 = bot.X.get_value() + SPD * (t2 - self.time)
        o = min(line, key=lambda o_: abs(o_ - (x2 + 0.6)))
        top = World(self, obs=(), zoom=PZ, elev=PE, cy=PT, lamp=True, t0=cue.t0)
        for k in ("X", "spd", "L"):
            getattr(top, k).set_value(getattr(bot, k).get_value())
        top.obs = line
        top.camg.set_value(o)
        top.badge_on.set_value(0.0)
        top.walls.set_value(0.0)
        for k in ("fig_tn", "fig_tr", "me_tr"):
            getattr(top, k).set_value(1.0)
        top.alpha.set_value(0.0)
        light_band(top, LIGHT_SPLIT, LIGHT_FULL[1])
        glow[id(top)] = ValueTracker(0.0)
        top.under.append(light_layer(top, False))
        top.over.append(lamp_flash(top))
        self.play(bot.cy.animate.set_value(PB), bot.zoom.animate.set_value(PZ),
                  bot.elev.animate.set_value(PE), bot.fig_tr.animate.set_value(1.0),
                  top.alpha.animate.set_value(1.0), bot.band[1].animate.set_value(LIGHT_SPLIT),
                  run_time=1.8, rate_func=smooth)
        at(t2)
        flash()
        cue("around the spot where it flashed")
        self.play(glow[id(top)].animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)

        # the question: the world stops, my picture slides down onto yours
        cue("Put the two pictures together")
        self.play(srate.animate.set_value(0.0), top.spd.animate.set_value(0.0),
                  bot.spd.animate.set_value(0.0), run_time=0.5)
        del flashes[:-1]
        # yours in front: mine, laid over it, drew its wheels over your picture's
        # figures
        self.bring_to_front(bot.mob)
        self.play(top.cy.animate.set_value(PB), top.camg.animate.set_value(bot.camg.get_value()),
                  top.fig_tn.animate.set_value(0.0), top.fig_tr.animate.set_value(0.0),
                  top.me_tr.animate.set_value(0.0), top.band[0].animate.set_value(LIGHT_FULL[0]),
                  bot.band[1].animate.set_value(LIGHT_FULL[1]),
                  # fits the gap to the next words (1.1 s)
                  run_time=max(0.9, min(1.6, cue.left("the same light is in two different places") - 0.05)),
                  rate_func=smooth)
        cue("the same light is in two different places")
        self.play(glow[id(top)].animate(rate_func=there_and_back).set_value(1.0),
                  glow[id(bot)].animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)

        # the overlaid picture runs: one flash, both cameras riding
        # with the train, so the one train stays put; my light (the track's)
        # stays round the spot it flashed and slides back with the track,
        # yours stays round the lamp; pushing in while the question is asked
        cue("So which picture is right?")
        self.play(sph.animate.set_value(0.0), run_time=0.35)
        flashes.clear()
        sph.set_value(1.0)
        top.gain.set_value(1.0)
        top.camg.set_value(bot.camg.get_value())
        srate.set_value(1.0)
        for v in (top, bot):
            v.spd.set_value(SPD)
        flash()
        self.play(*[v.zoom.animate.set_value(PZ * 1.45) for v in (top, bot)],
                  *[v.cy.animate.set_value(-0.6) for v in (top, bot)],
                  run_time=max(1.0, cue.left("this one question") + 0.2), rate_func=smooth)
        flash()
        self.wait(max(0.1, cue.left("to slow clocks") - 0.05))

        # under the clips: fade to nothing (the hook fades back to it)
        cue("to slow clocks")
        self.wait(0.5)
        self.play(top.alpha.animate.set_value(0.0), bot.alpha.animate.set_value(0.0), run_time=0.8)
        self.remove(top.mob, bot.mob)
        # the intro's question, after the clips: the two of us, asking; gone as section 1 opens
        you, me = speakers.pair(self, y=-0.4, dx=1.8, h=1.3)
        cue("What is that one idea?")
        self.play(you.appear(), me.appear(), you.ask.animate.set_value(1.0),
                  me.ask.animate.set_value(1.0), run_time=0.7)
        cue.until("The idea is easiest to see with a train", before=0.6)
        self.play(you.leave(), me.leave(), run_time=0.6)
        cue.until("The idea is easiest to see with a train")
