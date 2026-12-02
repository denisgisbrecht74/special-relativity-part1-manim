"""The hook's two pictures once more, held still under the answer (played by
S3Answer, `hook_hold`): mine above (we stand by the track), yours below (we
ride), one flash, the world stopped on the two spheres. On "our lengths"
the moving thing in each picture shrinks by gamma (`give_way`).

Physics: C = 1.6 units/s; the lamp at SPD = 0.6 C; T1 the moment, seconds
after the flash, the same number for each of us. Each sphere is c T1 around
its own observer's centre: the spot where the lamp flashed in mine, the lamp
in yours.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from manim import *

import sfx
import world as w
from stage3d import World, C
from s1_same_time import _sphere_in, LIGHT_PANES, LIGHT_SPLIT, LIGHT_FULL, light_band

SPD = 0.6 * C                               # 0.6 c, the speed section 1 names on screen
GAM = 1.0 / math.sqrt(1.0 - (SPD / C) ** 2)
T1 = 1.06                 # the moment, s after the flash (each of us)
RATE = 0.25               # the replay's slow motion


def hook_hold(scene, flash_after=0.9):
    """The hook's two pictures, unchanged ("Look at what that means for the
    picture we started with"): mine above (we stand by the track), yours below (we ride); one flash;
    the world stops on the two spheres and holds. Returns the glow trackers
    {"mine", "yours"} for the landing's beats."""
    PT, PB, PZ, PE = LIGHT_PANES
    line = [2.5 + 4.0 * k for k in range(-4, 14)]
    bot = World(scene, obs=(), riding=True, spd=SPD, x=0.0, zoom=PZ, elev=PE, cy=PB, lamp=True)
    top = World(scene, obs=(), spd=SPD, x=0.0, cam_x=1.4, zoom=PZ, elev=PE, cy=PT, lamp=True)
    for v in (top, bot):
        v.obs = line
        v.walls.set_value(0.0)
        v.lamp_on.set_value(1.0)
        v.alpha.set_value(0.0)
    top.badge_xy = np.array([-6.55, PT + 1.15, 0.0])
    bot.badge_xy = np.array([-6.55, PB + 1.15, 0.0])
    light_band(top, LIGHT_SPLIT, LIGHT_FULL[1])
    light_band(bot, LIGHT_FULL[0], LIGHT_SPLIT)
    sclk, srate = [0.0], ValueTracker(1.0)
    scene.add_updater(lambda dt: sclk.__setitem__(0, sclk[0] + srate.get_value() * dt))
    flashes = []
    glow = {"mine": ValueTracker(0.0), "yours": ValueTracker(0.0)}

    def light_layer(world, centred_on_lamp, g):
        def f(k):
            out = VGroup()
            for born, xg, fa in flashes:
                R = C * (sclk[0] - born)
                if R > 0:
                    cx = world.X.get_value() if centred_on_lamp else xg
                    out.add(_sphere_in(k, cx, R, fa.get_value(), world.band[0].get_value(),
                                       world.band[1].get_value(), g=g.get_value()))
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

    top.under.append(light_layer(top, False, glow["mine"]))
    top.over.append(lamp_flash(top))
    bot.under.append(light_layer(bot, True, glow["yours"]))
    bot.over.append(lamp_flash(bot))
    scene.play(top.alpha.animate.set_value(1.0), bot.alpha.animate.set_value(1.0), run_time=0.8)
    scene.wait(max(0.05, flash_after - 0.8))
    flashes.append((sclk[0], bot.X.get_value(), ValueTracker(1.0)))
    sfx.hit("flash", pan=0.0, gain=0.8)
    scene.wait(max(0.05, T1 - 0.25))
    scene.play(srate.animate.set_value(0.0), top.spd.animate.set_value(0.0),
               bot.spd.animate.set_value(0.0), run_time=0.5)

    def replay():
        """The flash once more in both pictures ("our postulate said
        that light moves at c for everyone"): the held spheres fade, the
        world runs on, the lamp flashes, and it stops on the moment again."""
        scene.play(*[f[2].animate.set_value(0.0) for f in flashes], srate.animate.set_value(1.0),
                   top.spd.animate.set_value(SPD), bot.spd.animate.set_value(SPD), run_time=0.4)
        flashes.clear()
        flashes.append((sclk[0], bot.X.get_value(), ValueTracker(1.0)))
        sfx.hit("flash", pan=0.0, gain=0.8)
        scene.wait(max(0.05, T1 - 0.25))
        scene.play(srate.animate.set_value(0.0), top.spd.animate.set_value(0.0),
                   bot.spd.animate.set_value(0.0), run_time=0.5)

    def give_way():
        """Our lengths give way: the moving thing in each picture shrinks by
        gamma. Mine (the track's): the train, 6 -> 4.8 about the lamp. Yours
        (the train's): the track, its sleepers 1.25 -> 1.0 and its observers
        closer, about the lamp's place. The spheres stay: the light is what
        did not have to change. Animations for one play."""
        kb, c = ValueTracker(1.0), bot.X.get_value()
        g0, o0 = bot.ground0, list(bot.obs)

        def track_in(dt):
            k_ = kb.get_value()
            bot.spacing.set_value(w.SLEEPER * k_)
            bot.ground0 = c + (g0 - c) * k_
            bot.obs = [c + (o - c) * k_ for o in o0]
        scene.add_updater(track_in)
        return [top.L.animate.set_value(top.L.get_value() / GAM), kb.animate.set_value(1.0 / GAM)]

    glow["replay"] = replay
    glow["give_way"] = give_way
    glow["worlds"] = (top, bot)
    return glow
