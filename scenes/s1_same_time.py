"""Section 1, "At the same time": one continuous shot of the 2.5D stage.

The scenes are cut only for rendering; each opens on the state the last one
ended on (`stage3d.save_state` / `load_state`, render them in order).

  S1Ride      the train passes; the camera rides along for the ball toss,
              steps off to the platform (the toss is an arc), catches up
              again (the track goes by); "the train and the track"
  S1Lamp      the lamp; the flash in the train's picture (both walls at
              once); rewind, change observer; the track's picture at a real
              train's speed (both at once), then at 0.6 c (rear first)

Physics. Section 1 draws the train at L = 6 in both pictures, as the voice
says (the train the same size in both, unquestioned until then). The
light runs at C = 1.6 units per second; at 0.6 c the track finds the rear
arrival 3/(1.6 + 0.96) = 1.17 s and the front one 3/(1.6 - 0.96) = 4.69 s
after the flash. The ball toss and the everyday flash are at speeds where
nothing relativistic is visible: there the camera may simply slow down to
the ground or catch up with the train. Around a relativistic flash, a
change of observer goes through a rewound, stopped world (`World.switch`).
While the light runs in the train's picture the ground slows almost to a
halt: we watch in slow motion, as for the track at a real train's speed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from manim import *

import math

import sfx
import speakers
import world as w
from narration import Cues
from stage3d import World, save_state, load_state, C, OBS_D, READOUT_SHIFT, BADGE_XY, _fade
from theme import ACCENT, FG, LIGHT, SECOND, THIRD, ZoomScene

OBS = ()          # the track's observer is shown only when needed (World.switch, the panes)
V = 0.6 * C


LIGHT_PANES = (1.05, -1.95, 0.62, 14.0)     # the two pictures (S1Ride's end, S1Light): top cy, bottom cy, zoom, elev
# so no sphere is clipped hard, each picture's light runs
# to the line halfway between the two pictures, and on its other side to the
# frame's edge (or the formula); it fades out over EDGE_FADE at either limit
# instead of stopping on a hard edge. The limits are screen heights, trackers
# on each World (`light_band`), animated with the picture they belong to.
# midway between the two lamps on screen (midway between the cameras, the
# lower sphere would always be cut)
LIGHT_SPLIT = -0.05
LIGHT_FULL = (-4.2, 4.2)
EDGE_FADE = 0.30


def light_band(world, lo, hi):
    world.band = (ValueTracker(lo), ValueTracker(hi))
    return world.band
SPD = 0.6 * C                               # 0.6 c on screen from "a steady speed" on


class S1Ride(ZoomScene):
    """The principle of relativity on the stage: the first picture is
    built up from nothing, each observer introduced only when named, the
    experiments put away before the turn. The camera is always one observer's eyes.

      (the hook has faded to nothing)
      "with a train"               the train appears on its own, the camera
                                   riding: nothing tells whether it moves
      "a long, straight track"     the track draws out under it, sliding by:
                                   now it moves
      "imagine you are on it"      the passenger, "You" over them, their pool,
                                   the coral corner marker
      "a wall without a window"    in through the near wall, facing the far
                                   one; the "?"; the ball, the pendulum and
                                   the water, each on its word, each as at rest
      "look out of the window"     the experiments put away first, then the
                                   turn to the window
      "there you see me"           the track's observers appear, "Me" over
                                   the one in the window
      "And since nothing inside"   back out to the side view, still riding:
                                   for you, I am the one who moves
      "Now look from my side"      we step off to stand with a track observer
                                   (their pool, the blue marker); every track
                                   observer bounces a ball; the camera hops on
                                   by itself (World.autohop), symmetric: from
                                   the train right of the middle to as far left
                                   of it
      "Then who is really moving?" the two of us above the picture, asking,
                                   then pointing at each other
      "the same situation"         the picture splits: mine above, yours
                                   below, the same world twice, both
                                   observers in both; your ball bounces too
      "for you on the train" /     each picture's observer lit as named
       "for me next to the track"

    S1Light continues the two pictures (saved as S1RideTop, S1RideBottom).
    Rejected: the window view before the challenge (it shows the motion the
    challenge says cannot be found); a 30 s ride along over the postulate
    (long stretches of one animation, at the start of the
    video); a hop with the train's front still in the frame."""

    def construct(self):
        cue = Cues(self, "The idea is easiest to see with a train")
        spd = SPD
        wd = World(self, obs=OBS, riding=True, spd=spd, x=0.0, zoom=1.25, elev=19.0, dist=12.5,
                   yaw=0.0, t0=cue.t0)
        wd.badge_on.set_value(0.0)
        wd.train_on.set_value(0.0)
        wd.track_reveal.set_value(0.0)
        wd.win = (2.1, 0.3, 1.62)

        # nothing, then the train, then the track under it
        cue("with a train")
        self.play(wd.train_on.animate.set_value(1.0), run_time=1.4)
        cue("a long, straight track")
        vr = v_live(wd.spd)
        d_ = max(0.0, cue.peek("at a steady speed") - self.time)      # 1.2 s into the track
        self.play(wd.track_reveal.animate(rate_func=rate_functions.ease_out_cubic).set_value(1.0),
                  FadeIn(vr, rate_func=lambda a: smooth(min(1.0, max(0.0, (2.4 * a - d_) / 0.6)))),
                  run_time=2.4)

        # you
        cue("imagine you are on it")
        self.play(wd.fig_tn.animate.set_value(1.0), wd.tag_tn.animate.set_value(1.0),
                  wd.me_tn.animate.set_value(1.0), wd.badge_on.animate.set_value(1.0), run_time=0.8)
        # in through the near wall as the wall is named; "You" goes with the figure
        self.wait(max(0.1, cue.peek("looking at a wall without a window") - 0.6 - self.time))
        wd.look_inside(run_time=2.6, extra=(wd.tag_tn.animate(rate_func=lambda a: min(1.0, 3 * a)).set_value(0.0),))

        # the experiments, each on its word, each as in a train standing still
        kit = dict(pend=ValueTracker(0.0), pour=ValueTracker(0.0))
        clock = dict(p=0.0, level=0.0, flow=0.0)

        def tick(dt):
            if kit["pend"].get_value() > 0:
                clock["p"] += dt
            if kit["pour"].get_value() > 0.5 and clock["level"] < 1.0:
                clock["level"] = min(1.0, clock["level"] + dt / 6.0)
            clock["flow"] = 1.0 if 0 < clock["level"] < 1.0 else max(0.0, clock["flow"] - 4 * dt)
        self.add_updater(tick)
        wd.over.append(lambda k: _pendulum(k, wd.X.get_value(),
                                           0.38 * math.sin(2 * math.pi * clock["p"] / 1.9),
                                           kit["pend"].get_value()))
        wd.over.append(lambda k: _pour(k, wd.X.get_value(), clock["level"], clock["flow"],
                                       kit["pour"].get_value()))
        wd.ball_at, wd.toss_y0, wd.toss_h, wd.toss_p = (0.0, -0.35), 0.1, 0.95, 1.2
        # the question is yours (we are your eyes): a "?" on the bare wall
        # until the experiments answer it (no long stills)
        cue("Can you think of a way to prove")
        ask = MathTex("?", color=ACCENT).scale(2.4).move_to(UP * 0.7).set_opacity(0.85)
        self.play(FadeIn(ask, scale=0.8), run_time=0.8)
        self.play(ask.animate(rate_func=there_and_back).scale(1.08), run_time=1.6)
        cue("bouncing a ball")
        wd.toss.set_value(0.0)                  # from the floor, up
        wd.toss_rate.set_value(1.0)
        self.play(FadeOut(ask), run_time=0.4)
        cue("swinging a pendulum")
        self.play(kit["pend"].animate.set_value(1.0), run_time=0.8)
        cue("or pouring some water")
        self.play(kit["pour"].animate.set_value(1.0), run_time=0.6)

        # put away first (before the transition, not during it)
        cue("Your next thought might be to look out")
        self.play(kit["pend"].animate.set_value(0.0), kit["pour"].animate.set_value(0.0),
                  wd.balls_on.animate.set_value(0.0), run_time=0.7)
        wd.toss.set_value(-1.0)
        wd.toss_rate.set_value(0.0)
        wd.balls_on.set_value(1.0)
        self.remove_updater(tick)
        wd.over.clear()
        # one observer centred in the window on "me". Facing the window,
        # ahead (+x) is on the left, and the ground slides to the right
        t_me = cue.peek("me, standing next to the track")
        x_me = wd.X.get_value() + spd * (t_me + 0.3 - self.time)
        wd.obs = [x_me + OBS_D * k for k in range(-2, 24)]
        wd.tag_x = x_me
        wd.turn_to_window(run_time=2.6)
        cue("me, standing next to the track")
        self.play(wd.fig_tr.animate.set_value(1.0), wd.tag_tr.animate.set_value(1.0), run_time=0.6)
        self.wait(1.6)
        self.play(wd.tag_tr.animate.set_value(0.0), run_time=0.6)

        # back out, still riding: for you, I am the one going by
        cue("And since nothing inside the train can tell you")
        wd.leave_window(run_time=2.4, extra=(wd.fig_tn.animate.set_value(1.0),
                                              wd.me_tn.animate.set_value(1.0)))

        # my side: step off ahead of the train, and stand with the next
        # observer the train comes to
        cue("Now look from my side")
        x_end = min(o for o in wd.obs if o > wd.camg.get_value() + 0.5 * spd * 1.6 + 1.6)
        T = 1.6 + 0.12 * (x_end - wd.camg.get_value())
        x_stop = wd.camg.get_value() + 0.5 * spd * T
        print(f"[S1Ride] step-off lead {x_end - x_stop:.2f} in {T:.2f} s")
        self.play(wd.gain.animate.set_value(0.0), wd.who.animate.set_value(0.0),
                  wd.camo.animate.set_value(x_end - x_stop), wd.me_tr.animate.set_value(1.0),
                  wd.me_tn.animate.set_value(0.0), run_time=T, rate_func=smooth)
        wd.camg.set_value(wd.camg.get_value() + wd.camo.get_value())
        wd.camo.set_value(0.0)
        wd.autohop = dict(sym=True, dur=1.2)
        # the very same experiments: a ball at every track observer, in step
        cue("I can do the very same experiments here")
        wd.toss_p = 1.2
        wd.tr_ball = dict(all=True, dx=0.45, t=0.0)
        wd.balls_on.set_value(0.0)
        self.play(wd.balls_on.animate.set_value(1.0), run_time=0.4)

        # who is moving? the two of us, above the picture
        you, me = speakers.pair(self, y=2.35, dx=4.2, h=1.0)
        cue("Then who is really moving?")
        # the speed goes with the question: whose speed is it? (the two
        # speakers stand where it sat)
        self.play(you.appear(), me.appear(), FadeOut(vr), run_time=0.5)
        self.play(you.turn.animate.set_value(1.0), me.turn.animate.set_value(-1.0),
                  you.ask.animate.set_value(1.0), me.ask.animate.set_value(1.0), run_time=0.8)
        cue("You say it is me")
        self.play(you.ask.animate.set_value(0.0), me.ask.animate.set_value(0.0),
                  you.point_at(me.head()), run_time=0.6)
        cue("I say it is you")
        self.play(you.lower(), me.point_at(you.head()), run_time=0.6)
        cue("And neither of us has any experiment")
        self.play(me.lower(), you.turn.animate.set_value(0.0), me.turn.animate.set_value(0.0),
                  run_time=0.8)

        # the same situation, the other way round: the picture splits, mine
        # above, yours below, the same world twice
        cue("We are in exactly the same situation")
        PT, PB, PZ, PE = LIGHT_PANES
        yo = World(self, obs=OBS, riding=True, spd=spd, zoom=PZ, elev=PE, cy=PB, t0=cue.t0)
        for k in ("X", "spd", "L", "toss"):
            getattr(yo, k).set_value(getattr(wd, k).get_value())
        yo.camg.set_value(wd.X.get_value())
        yo.ground0, yo.obs, yo.toss_p = wd.ground0, wd.obs, wd.toss_p
        yo.tr_ball = dict(wd.tr_ball)
        for k in ("fig_tn", "fig_tr", "me_tn"):
            getattr(yo, k).set_value(1.0)
        yo.who.set_value(1.0)
        yo.badge_xy = np.array([-6.6, PB + 0.75, 0.0])
        yo.alpha.set_value(0.0)
        # your ball, by the passenger, in step with mine (both pictures),
        # starting on the floor as mine touch down
        self.play(you.leave(), me.leave(), run_time=0.5)
        self.wait(wd.toss_p - wd.tr_ball["t"] % wd.toss_p)
        yo.tr_ball = dict(wd.tr_ball)
        for v in (wd, yo):
            v.ball_at, v.toss_y0, v.toss_h = (-1.7 + 0.5, 0.45), 0.0, 1.0
            v.toss.set_value(wd.tr_ball["t"])
            v.toss_rate.set_value(1.0)
        wd.badge_on.set_value(0.0)
        wd.badge_xy = np.array([-6.6, PT + 0.75, 0.0])
        self.play(wd.cy.animate.set_value(PT), wd.zoom.animate.set_value(PZ),
                  wd.elev.animate.set_value(PE), yo.alpha.animate.set_value(1.0),
                  wd.badge_on.animate.set_value(1.0), yo.badge_on.animate.set_value(1.0),
                  run_time=2.0, rate_func=smooth)
        # a narrower picture: hop a little earlier, so the train stays in it
        wd.autohop = dict(sym=True, dur=1.2)

        # each of us lit as named
        cue("for you on the train")
        self.play(yo.here_tn.animate(rate_func=there_and_back).set_value(1.2),
                  wd.here_tn.animate(rate_func=there_and_back).set_value(1.2), run_time=0.8)
        cue("and for me next to the track")
        self.play(wd.here_tr.animate(rate_func=there_and_back).set_value(1.2),
                  yo.here_tr.animate(rate_func=there_and_back).set_value(1.2), run_time=1.2)
        # the postulate boxed, in the voice's words; lit again on "all the laws", gone before electromagnetism comes in
        cue("In other words, the laws of physics are the same")
        # the seam: my camera keeps
        # standing with an observer and hopping to the next; a hop that could
        # not finish before the cut does not start, so S1Light opens on a
        # standing camera. The hops depend on the frame rate: the saved state
        # must come from a 30 fps run
        t_end = cue.peek("Because one of those laws is electromagnetism")

        def last_hops(dt):
            if t_end - self.time < wd.autohop.get("dur", 1.2) + 0.1:
                wd.autohop["hold"] = True
        self.add_updater(last_hops)
        law = MathTex(r"\text{The laws of physics are the same for every inertial observer}",
                      color=FG).scale(0.75).move_to(UP * 3.35)
        law_box = SurroundingRectangle(law, color=FG, buff=0.14, stroke_width=2.0)
        self.play(Write(law), Create(law_box), run_time=1.6)
        cue("all the laws of physics")
        self.play(VGroup(law, law_box).animate(rate_func=there_and_back).scale(1.06), run_time=1.0)
        cue.until("Because one of those laws is electromagnetism", before=0.7)
        self.play(FadeOut(law), FadeOut(law_box), run_time=0.7)
        cue.until("Because one of those laws is electromagnetism")
        self.remove_updater(last_hops)
        print(f"[S1Ride] ends with the train {wd.X.get_value() - wd.camg.get_value():+.2f} from the camera,"
              f" hop {wd._hop}")
        wd.chase = None
        wd.autohop = None
        wd._hop = None
        save_state("S1RideTop", wd)
        save_state("S1RideBottom", yo)


PLAIN_START = 0.65597853                 # what the last play of S1Light adds by itself (its speed ramp)


class S1Light(ZoomScene):
    """Electromagnetism fixes c, continued from S1Ride's two pictures. c = 1/sqrt(mu_0 eps_0) comes in above the
    two pictures and stays. The bouncing balls go as electromagnetism is
    named; without comment the walls go, a
    flatcar with its passenger and a lamp is left, and the same lamp flashes
    in both pictures, both observers in both (the setup is
    the same in both, so both show both):

      above, my picture    we stand with a track observer: the light is a
                           sphere around where the lamp flashed, and the
                           lamp drives on, off its centre
      below, yours         we ride with the passenger: the sphere stays
                           round the lamp, the track slides

    The upper camera follows the train from observer to observer.

    The lamp flashes again on each of the voice's words about the formula;
    the last flash is timed so the world slows to a stop on two well-grown
    spheres. Before that last flash, on "Throw a ball on the train", the
    passenger lobs a ball forward in both pictures: in mine it keeps up with
    the train, in yours it drifts slowly forward; then the light, which does
    not take the train's speed. Then the upper picture slides down onto the lower, lined up on
    the track: my sphere around the spot where the lamp flashed, yours
    around the lamp, the same size, two centres. They do not fit ("How can
    both of us be right?"). My picture fades, yours grows back to the whole
    frame, the walls come back, the observers' figures go (from section 2
    on, the corner marker and what moves say whose picture it is), and the train rolls on.

    Each picture's light is clipped to its own band (`light_band`), so a
    sphere never runs into the other picture or the formula; the band moves
    with the picture, so the two line up when overlaid.

    Physics: the lamp moves at 0.6 c (0.96 against light's 1.6 units per second), so
    the sphere's centre and the lamp visibly part in the track's picture.
    Each picture shows the light at c in every direction for that observer,
    which is all the postulate says; how both can hold at once is section
    2's question. Rejected: one flash seen by one observer (a
    speed that is the same for everyone needs two observers to show it); the
    two flashes one after the other (one lamp, two pictures at once)."""

    def construct(self):
        cue = Cues(self, "Because one of those laws is electromagnetism")
        top = World(self, obs=OBS, t0=cue.t0)
        load_state("S1RideTop", top)
        bot = World(self, obs=OBS, t0=cue.t0)
        load_state("S1RideBottom", bot)
        for v in (top, bot):
            v.toss_p, v.ball_at, v.toss_y0, v.toss_h = 1.2, (-1.7 + 0.5, 0.45), 0.0, 1.0
            v.tr_ball["all"] = True
            v.toss_rate.set_value(1.0)
        spd = bot.spd.get_value()
        home = dict(cy=-0.5, zoom=1.25, elev=19.0)
        PT, PB, PZ, PE = LIGHT_PANES
        # the hops go on as in S1Ride (the camera stood and the
        # train drove out of my picture for four seconds), until the lamp
        top.autohop = dict(sym=True, dur=1.2)
        t_lamp = cue.peek("Say we put a lamp in the middle of the train")

        def hops(dt):
            if top.autohop is not None and t_lamp - self.time < 1.3:
                top.autohop["hold"] = True
        self.add_updater(hops)

        # the bouncing balls go as electromagnetism comes in
        self.play(*[v.balls_on.animate.set_value(0.0) for v in (top, bot)], run_time=0.8)
        for v in (top, bot):
            v.toss.set_value(-1.0)
            v.toss_rate.set_value(0.0)
            v.tr_ball = None

        cue("c, which comes out of these two constants")
        c_eq = MathTex(r"c", "=", r"\frac{1}{\sqrt{\mu_0\,\varepsilon_0}}").scale(0.95).move_to(UP * 2.95)
        c_eq[0].set_color(LIGHT)
        self.play(Write(c_eq), run_time=1.2)

        # the light: one clock for both pictures, stopped at the end
        sclk, srate = [0.0], ValueTracker(1.0)
        self.add_updater(lambda dt: sclk.__setitem__(0, sclk[0] + srate.get_value() * dt))
        flashes = []                      # (born on sclk, ground x of the lamp then)
        sph = ValueTracker(1.0)
        glow = {id(top): ValueTracker(0.0), id(bot): ValueTracker(0.0)}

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

        # "Throw a ball on the train, and it takes the train's speed with
        # it" (shown, since the light is compared to it):
        # both pictures tilt up to look down from above, and the ball is
        # thrown off the flatcar's far side, on the light's clock. It is drawn
        # relative to the train, so in your picture it flies straight out
        # sideways, and in mine on a diagonal, keeping up with the train;
        # the next flash's circle stays round the flash spot. Rejected: a
        # forward lob seen from the side (it just rode along with the train
        # in both pictures). Everyday-speed physics: the ball's own speed is
        # small, so u + v is the honest picture here
        THROW_Z, THROW_T, THROW_H = 2.2, 4.0, 0.9      # out to the far side, 4 s in the air
        TOP_ELEV = 62.0                                # the look from above
        throw = {}

        def thrown(world):
            def f(k):
                if "t0" not in throw:
                    return VGroup()
                tau = sclk[0] - throw["t0"]
                if tau < 0:
                    return VGroup()
                a = float(np.clip(1.0 - (tau - THROW_T) / 0.6, 0.0, 1.0)) * throw["on"].get_value()
                if a < 0.01:
                    return VGroup()
                u = min(tau, THROW_T) / THROW_T
                at = (world.X.get_value() - 1.2,
                      w.Y_FLOOR + 0.12 + 4 * THROW_H * u * (1 - u), -THROW_Z * u)
                if not k.sees(at):
                    return VGroup()
                sc = k.scale(at)
                return VGroup(w.glow(k(at), THIRD, 0.3 * sc, strength=0.6 * a),
                              Dot(k(at), radius=0.12 * sc, color=THIRD).set_opacity(a))
            return f

        # between the flashes the
        # upper picture goes on from observer to observer with the train, as in
        # S1Ride, whichever way it runs; not just before a flash or while its
        # sphere is young
        fol = dict(on=False, hop=None, hold=0.0, ahead=1e9)
        HOP = 1.5

        def follow(dt):
            if fol["hop"] is not None:
                t_, c0, d_ = fol["hop"]
                t_ += dt
                top.camg.set_value(c0 + d_ * OBS_D * smooth(min(1.0, t_ / HOP)))
                fol["hop"] = None if t_ >= HOP else (t_, c0, d_)
                return
            v_ = top.spd.get_value()
            if not fol["on"] or abs(v_) < 0.3 or self.time < fol["hold"] or self.time > fol["ahead"] - HOP - 0.1:
                return
            d_ = np.sign(v_)
            if (top.X.get_value() - top.camg.get_value()) * d_ > max(0.5, 0.5 * (OBS_D - abs(v_) * HOP)):
                fol["hop"] = (0.0, top.camg.get_value(), d_)
        self.add_updater(follow)

        def step_to(t_next, run_time=1.2):
            """The upper picture is with the track observer the lamp will be
            passing at t_next (we stand, as in S1Ride)."""
            if fol["hop"] is not None:            # a hop under way brings it there
                return
            x_next = top.X.get_value() + top.spd.get_value() * (t_next - self.time - run_time)
            o = min(top.obs, key=lambda o_: abs(o_ - (x_next + 0.6 * np.sign(top.spd.get_value() or 1))))
            if abs(o - top.camg.get_value()) > 0.1:
                self.play(top.camg.animate.set_value(o), run_time=run_time, rate_func=smooth)

        # the balls and the walls go, the lamp comes, in both pictures
        cue("Say we put a lamp in the middle of the train")
        self.remove_updater(hops)
        top.autohop = None
        t_fl = cue.peek("and let it flash") + 0.55
        F_LO = 2.45                       # the formula's lower edge: the top picture's light stops below it
        light_band(top, LIGHT_SPLIT, F_LO)
        light_band(bot, LIGHT_FULL[0], LIGHT_SPLIT)
        top.under.append(light_layer(top, False))
        top.over.append(lamp_flash(top))
        bot.under.append(light_layer(bot, True))
        bot.over.append(lamp_flash(bot))
        for v in (top, bot):
            v.over.append(thrown(v))
        self.play(*[m for v in (top, bot) for m in (v.walls.animate.set_value(0.0),
                                                     v.lamp_on.animate.set_value(1.0))],
                  run_time=1.0)
        step_to(t_fl, run_time=1.0)
        fol["on"] = True

        # the same lamp flashing in both pictures, each flash on its words
        # (no loop). Before a flash the upper picture steps on to
        # the track observer the lamp is about to pass, so the lamp never
        # leaves it
        def flash():
            flashes.append((sclk[0], bot.X.get_value()))
            del flashes[:-2]
            fol["hold"], fol["ahead"] = self.time + 1.4, 1e9
            sfx.hit("flash", pan=sfx.pan_of(bot.cam(), (bot.X.get_value(), w.Y_MID, 0.0)))

        def at(t):
            if t - self.time > 0.04:
                self.wait(t - self.time)

        def speed(v):
            return [top.spd.animate.set_value(v), bot.spd.animate.set_value(v)]

        at(t_fl)
        flash()
        t2 = cue.peek("down here") + 0.2
        fol["ahead"] = t2
        step_to(t2)
        at(t2)
        flash()
        # the speed, on "far faster than any real one", live through the
        # knob below (it reads the lamp's speed as the voice turns it)
        vr = v_live(top.spd)
        cue("we drew the train far faster than any real one")
        self.play(FadeIn(vr, shift=DOWN * 0.1), run_time=0.6)
        self.play(vr.animate(rate_func=there_and_back).scale(1.15), run_time=0.8)
        # the formula: nothing in it about the lamp, its speed or its direction
        cue("And the reason the two pictures differ is right there in the formula")
        self.play(c_eq.animate(rate_func=there_and_back).scale(1.12), run_time=1.0)
        cue("not how fast it is moving")
        self.play(*speed(0.8 * C), run_time=0.8, rate_func=smooth)      # 0.80 c on the readout
        step_to(self.time + 0.7, run_time=0.6)
        flash()
        cue("and not in which direction")
        self.wait(8 / 30)                 # so that the scene ends where S1Lamp begins (X_END below)
        self.play(*speed(-0.6 * C), run_time=1.0, rate_func=smooth)     # -0.60 c
        step_to(self.time + 0.7, run_time=0.6)
        flash()
        cue("we also have the same two constants")
        self.play(c_eq[2].animate(rate_func=there_and_back).scale(1.15).set_color(LIGHT), run_time=1.0)
        t5 = cue.peek("light moves at the same speed c for both of us") + 0.9
        fol["ahead"] = t5
        step_to(t5)
        at(t5)
        flash()
        cue("no matter how the lamp is moving")
        self.play(*speed(spd), run_time=1.2, rate_func=smooth)
        # the ball thrown on the train, in both pictures
        cue("Throw a ball on the train")
        throw["t0"], throw["on"] = sclk[0], ValueTracker(1.0)
        self.play(top.elev.animate.set_value(TOP_ELEV), bot.elev.animate.set_value(TOP_ELEV),
                  run_time=0.9, rate_func=smooth)
        # the last flash timed so the world stops on two well-grown spheres
        t_hold = cue.peek("You may know this as the second postulate") - 1.4
        # 0.45 s before: grown further, the spheres would be cut by the formula
        # and by each other's picture all through the postulate
        last = t_hold - 0.45
        fol["ahead"] = last
        step_to(last)
        # back down to the side view, before the flash
        self.play(top.elev.animate.set_value(LIGHT_PANES[3]), bot.elev.animate.set_value(LIGHT_PANES[3]),
                  run_time=max(0.6, min(1.4, last - self.time - 0.05)), rate_func=smooth)
        at(last)
        flash()
        top.band[1].set_value(F_LO + 0.25)   # it stops below the formula: no fading edge on it
        (lambda d_: self.wait(d_) if d_ > 0.04 else None)(t_hold - self.time)
        fol["on"] = False
        vr.hold()                         # the picture freezes; the train has not stopped
        self.play(srate.animate.set_value(0.0), *speed(0.0), run_time=0.8)
        del flashes[:-1]

        # my picture slides down onto yours, lined up on the track, as the
        # voice puts the same light in two places;
        # what the voice names lights
        # up, the spheres, the formula, the spheres
        beats = [(cue.peek("the second postulate of special relativity"), "g"),
                 (cue.peek("just applied to electromagnetism"), "c"),
                 (cue.peek("why it has to look like this"), "g")]
        base = c_eq.copy()

        def named(dt):
            a_ = {"g": 0.0, "c": 0.0}
            for tb, what in beats:
                x = (self.time - tb) / 1.5
                if 0.0 < x < 1.0:
                    a_[what] = there_and_back(x)
            for pn in (top, bot):
                glow[id(pn)].set_value(a_["g"])
            c_eq.become(base.copy().scale(1.0 + 0.1 * a_["c"]))
        self.add_updater(named)
        cue("Neither picture is wrong")
        self.remove_updater(named)
        self.play(c_eq.animate(rate_func=there_and_back).scale(1.08), run_time=1.0)
        cue("And yet they put the same light in two different places")
        top.badge_on.set_value(0.0)
        self.bring_to_front(bot.mob)      # its figures in front of both trains
        self.play(top.cy.animate.set_value(PB), top.camg.animate.set_value(bot.camg.get_value()),
                  top.fig_tn.animate.set_value(0.0), top.fig_tr.animate.set_value(0.0),
                  top.me_tr.animate.set_value(0.0), top.band[0].animate.set_value(LIGHT_FULL[0]),
                  bot.band[1].animate.set_value(F_LO), run_time=2.0, rate_func=smooth)
        # both spheres lit together: two centres
        self.play(glow[id(top)].animate(rate_func=there_and_back).set_value(1.0),
                  glow[id(bot)].animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        # the question to the viewer: the two of us, facing each other
        you, me = speakers.pair(self, y=0.55, dx=2.6, h=1.25)
        cue("So how can both of us be right?")
        self.play(you.appear(), me.appear(), run_time=0.5)
        self.play(you.turn.animate.set_value(1.0), me.turn.animate.set_value(-1.0),
                  you.ask.animate.set_value(1.0), me.ask.animate.set_value(1.0), run_time=0.8)

        # back to your picture alone, a flatcar with its lamp: S1Lamp's light
        # is the sphere once more before the walls come back to give it
        # something to hit; the figures go
        cue.until("A sphere of light is hard to pin down", before=2.4)
        self.play(top.alpha.animate.set_value(0.0), sph.animate.set_value(0.0),
                  FadeOut(c_eq), FadeOut(vr), you.leave(), me.leave(), run_time=1.0)
        flashes.clear()
        bot.badge_on.set_value(0.0)
        bot.badge_xy = np.array(BADGE_XY)
        # the track under the train as S1Lamp opens on it: the rest of
        # the way, under a frame's worth, laid into the train's start
        X_END, rest, done = 148.0746666666634, ValueTracker(0.0), [0.0]
        x_plain = bot.X.get_value() + PLAIN_START
        print(f"[X_END] rest {X_END - x_plain:+.4f}", flush=True)

        def lay(dt):
            d_ = rest.get_value() * (X_END - x_plain) - done[0]
            done[0] += d_
            bot.X.increment_value(d_)
            bot.camg.increment_value(d_)
        self.add_updater(lay)
        self.play(rest.animate.set_value(1.0), bot.cy.animate.set_value(home["cy"]), bot.zoom.animate.set_value(home["zoom"]),
                  bot.elev.animate.set_value(home["elev"]), bot.spd.animate.set_value(spd),
                  bot.fig_tn.animate.set_value(0.0), bot.fig_tr.animate.set_value(0.0),
                  bot.me_tn.animate.set_value(0.0),
                  bot.badge_on.animate.set_value(1.0), run_time=1.4, rate_func=smooth)
        bot.under.clear()
        bot.over.clear()
        self.remove(top.mob)
        cue.until("A sphere of light is hard to pin down")
        save_state("S1Light", bot)


class S1Lamp(ZoomScene):
    """Which wall first. We ride
    with the passenger on the flatcar S1Light left; "a sphere of light is
    hard to pin down, it is everywhere at once": the lamp flashes once more,
    its sphere spreading out unhindered; "something to hit, the walls of the
    train": the walls come back. Then the flash in your picture, in slow
    motion (the ground slows too), its light the same sphere, cut to the
    car's inside (`world.car_sphere`): once it has outgrown the car's height
    only its two fronts are left, and they reach both walls at once.
    Rewound, the train backs up to a track observer, and we stand with them;
    the arrow v = 0.60 c says the speed while it stands, through "What do
    you think happens?" and its pause; the flash is timed so the rear wall
    lights up on "The rear wall lights up first" (1.17 s after the flash),
    the front one 3.5 s later, on "quite a bit later".

    No observer figures from here on (the corner marker
    and what moves tell whose picture it is). Rejected: the real-train run
    first; lighting the observers as they are named."""

    def construct(self):
        cue = Cues(self, "A sphere of light is hard to pin down")
        wd = World(self, obs=OBS, t0=cue.t0)
        load_state("S1Light", wd)
        wd.lamp_on.set_value(1.0)
        # the sphere unhindered, as in the hook and S1Light: no walls yet
        clk, born = [0.0], [None]
        self.add_updater(lambda dt: clk.__setitem__(0, clk[0] + dt))
        free_a = ValueTracker(1.0)

        def free(k):
            if born[0] is None or free_a.get_value() < 0.01:
                return VGroup()
            age = clk[0] - born[0]
            out = VGroup()
            lit = math.exp(-age / 0.35)
            if lit > 0.02:
                out.add(w.lamp(k, wd.X.get_value(), lit))
            out.add(_sphere(k, wd.X.get_value(), 0.75 * C * age, free_a.get_value()))
            return out
        wd.over.append(free)
        self.wait(0.3)
        born[0] = clk[0]
        sfx.hit("flash", pan=sfx.pan_of(wd.cam(), (wd.X.get_value(), w.Y_MID, 0.0)))
        cue("it is everywhere at once")
        self.wait(0.6)
        self.play(free_a.animate.set_value(0.0), run_time=min(1.2, cue.left("the walls of the train")))
        wd.over.remove(free)
        cue("the walls of the train")
        self.play(wd.walls.animate.set_value(1.0), run_time=1.0)
        cue("Which wall does it reach first?")
        self.play(wd.zoom.animate.set_value(1.35), run_time=1.2, rate_func=smooth)

        # the flash in the train's picture, in slow motion, as a sphere
        cue("First, let's look at the flash in your picture")
        wd.sphere.set_value(1.0)
        wd.start_flash("train", pre=0.25)
        # slow enough that the light reaches the walls as the voice says so
        r = (0.25 + 3.0 / C) / max(2.0, cue.peek("It reaches both walls at the same moment") + 0.3 - self.time)
        wd.run(0.6, rate=r, spd=0.05)
        cue("Rewind, and watch the very same flash")
        # rewound straight to the fast train's start: the lamp
        # a little before the track observer, whom it will pass as it
        # flashes; we stand with them, back a little (the front wall will
        # light up far ahead)
        pre = 1.4
        x_obs = max(o for o in wd.obs if o <= wd.X.get_value() - 0.3)
        wd.rewind(A=-pre, X=x_obs - V * pre, run_time=1.4)
        wd.flash = None
        wd.switch("track", cam_x=x_obs + 2.25, run_time=1.0,
                  extra=(wd.me_tr.animate.set_value(1.0), wd.me_tn.animate.set_value(0.0),
                         wd.zoom.animate.set_value(1.0)))
        wd.flash = dict(mode="track", fx=x_obs, vf=V)
        # it will move fast: its arrow and speed, on while it stands, through
        # the question
        fast = MathTex(r"v = 0.60\,c", color=SECOND).scale(0.8).to_corner(UL, buff=0.45).shift(RIGHT * READOUT_SHIFT)
        wd.v_len.set_value(3.0 * 0.6)
        self.play(wd.v_on.animate.set_value(1.0), FadeIn(fast), run_time=0.6)
        # the rear wall lights up on its words: the flash 1.17 s before
        tr = 3.0 / (C + V)
        flash_at = cue.peek("The rear wall lights up first") - tr
        if flash_at - pre - self.time > 1e-3:
            self.wait(flash_at - pre - self.time)
        # now it really moves: the arrow goes
        wd.A_stop = max(wd.arrivals()) + 0.6
        self.play(wd.arate.animate.set_value(1.0), wd.v_on.animate.set_value(0.0),
                  run_time=0.4, rate_func=smooth)
        cue.until("But why? Watch what the train does")
        save_state("S1Lamp", wd)


def readout(tex):
    return MathTex(tex, color=SECOND).scale(0.8).to_corner(UL, buff=0.45).shift(RIGHT * READOUT_SHIFT)


def v_live(spd):
    """The train's speed as a live readout "v = 0.60 c" where readout() puts
    it, following the tracker `spd` (stage units/s) while the voice turns the
    speed; .hold() keeps the last value when the picture is frozen rather
    than slowed (show the speed where it is spoken of)."""
    num = DecimalNumber(spd.get_value() / C, num_decimal_places=2, include_sign=False)
    g = VGroup(MathTex(r"v ="), num, MathTex(r"c")).set_color(SECOND).scale(0.8)

    def lay(m):
        num.set_value(spd.get_value() / C)
        m.arrange(RIGHT, buff=0.12)
        m[2].shift(LEFT * 0.04)
        m.to_corner(UL, buff=0.45).shift(RIGHT * READOUT_SHIFT)
    lay(g)
    g.add_updater(lay)
    g.hold = lambda: g.clear_updaters()
    return g


class S1Why(ZoomScene):
    """Why the rear wall first: the replay at half speed, the train's
    outline left where it was at the flash, each wall's way growing in
    coral on the track bed, each lit as the voice names it; then the
    light's two ways in gold, "c in both directions", the short one and the
    long one lit on their words, and the replay once more. Then the two
    answers, one picture each, each run to its end: the train's (both at
    once), the track's again (rear first); the two of us with our answers,
    T' = 0 and T > 0; the term named as it is said ("relativity of
    simultaneity"). "What does this mean for our two spheres?" Both
    spheres in the one train, as in the hook; they come apart, mine up and
    yours down, "my now" and "your now", and run on at the same speed to
    the rear arrival: in yours the front wall is lit with it, in mine it is
    still dark. The zoom stays (no rapid zooms in and out). Rejected: pulses on the
    observers, slow zooms over the term (filler)."""

    def construct(self):
        cue = Cues(self, "But why? Watch what the train does")
        wd = World(self, obs=OBS, t0=cue.t0)
        load_state("S1Lamp", wd)
        self.add(readout(r"v = 0.60\,c"))
        L = wd.L.get_value()
        extras = ValueTracker(1.0)
        gold = ValueTracker(0.0)
        lit = {-1: ValueTracker(0.0), 1: ValueTracker(0.0)}      # a wall's way lit as it is named
        glit = {-1: ValueTracker(0.0), 1: ValueTracker(0.0)}     # the light's way lit as it is named

        cue("while the light is on its way")
        wd.rewind(A=-0.25, run_time=1.4)
        fx = wd.flash["fx"]

        def ghost(k):
            if wd.A.get_value() < 0 or extras.get_value() < 0.01:
                return VGroup()
            return w.ghost_train(k, fx, L, 0.35 * extras.get_value())

        def ways(k):
            a, e = wd.A.get_value(), extras.get_value()
            out = VGroup()
            if a <= 0 or e < 0.01:
                return out
            tr, tf = wd.arrivals()
            out.add(w.bed_segment(k, fx - L / 2, fx - L / 2 + V * min(a, tr), ACCENT, lane=1,
                                  opacity=e),
                    w.bed_segment(k, fx + L / 2, fx + L / 2 + V * min(a, tf), ACCENT, lane=1,
                                  opacity=e))
            for sgn, t_ in ((-1, tr), (1, tf)):
                h_ = lit[sgn].get_value() * e
                if h_ > 0.01 and min(a, t_) > 0.02:
                    x0 = fx + sgn * L / 2
                    out.add(w.bed_segment(k, x0, x0 + V * min(a, t_), ACCENT, lane=1, width=16,
                                          opacity=0.4 * h_))
            g = gold.get_value() * e
            if g > 0.01:
                out.add(w.bed_segment(k, fx - C * tr * g, fx, LIGHT, lane=0, opacity=e),
                        w.bed_segment(k, fx, fx + C * tf * g, LIGHT, lane=0, opacity=e))
                for sgn, t_ in ((-1, tr), (1, tf)):
                    h_ = glit[sgn].get_value() * e * g
                    if h_ > 0.01:
                        xa, xb = (fx - C * t_, fx) if sgn < 0 else (fx, fx + C * t_)
                        out.add(w.bed_segment(k, xa, xb, LIGHT, lane=0, width=18,
                                              opacity=0.35 * h_))
            return out

        wd.under += [ghost, ways]
        # the track's people dimmed while we measure (their figures stood
        # over the ways and their labels); back at S1Algebra's end
        self.play(wd.obs_alpha.animate.set_value(0.3), run_time=0.4)
        wd.run(0.4, rate=0.5)
        cue("so the rear wall comes toward the light")
        self.play(lit[-1].animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        cue("and the front wall runs away from it")
        self.play(lit[1].animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        cue("And since light moves at c in both directions")
        self.play(gold.animate.set_value(1.0), run_time=1.6)
        cue("the shorter way back")
        self.play(glit[-1].animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        cue("than the longer way forward")
        self.play(glit[1].animate(rate_func=there_and_back).set_value(1.0), run_time=0.9)
        # no replay here: each answer below is run once, to its end

        # the two answers: the same flash in the train's picture, then the
        # track's again, each run to its end
        # (the props' fade and the rewind run in the beat before "Think about
        # what that means")
        self.play(extras.animate.set_value(0.0), run_time=0.5)
        wd.under.clear()
        fl = dict(wd.flash)
        cam_tr = wd.camg.get_value()
        wd.rewind(A=-0.3, run_time=0.45)
        wd.flash = None
        cue("Think about what that means")
        wd.switch("train", run_time=0.5, extra=(wd.me_tr.animate.set_value(0.0),
                                                 wd.me_tn.animate.set_value(1.0)))
        wd.start_flash("train", pre=0.25)
        wd.run(0.5, rate=2.0, spd=V)

        def to_the_end(extra=0.3):
            """Hold until this picture's last wall has lit (and a beat more)."""
            need = (max(wd.arrivals()) + extra - wd.A.get_value()) / max(wd.arate.get_value(), 1e-3)
            if need > 0.04:
                self.wait(need)
        # your answer, both walls at once, seen before mine (it was rewound
        # 0.2 s before the light got there)
        to_the_end()
        wd.rewind(A=-0.3, X=fl["fx"] - V * 0.3, run_time=0.45)
        wd.flash = fl
        wd.switch("track", cam_x=cam_tr, run_time=0.55,
                  extra=(wd.me_tr.animate.set_value(1.0), wd.me_tn.animate.set_value(0.0)))
        wd.run(0.4, rate=2.0)

        # the two answers : the two of us above the
        # picture, each with our own answer; neither made a mistake
        cue("and two different answers")
        you, me = speakers.pair(self, y=2.45, dx=4.4, h=1.0)
        a_you = MathTex("T' = 0", color=ACCENT).scale(0.85).next_to(you.at + UP * 0.25, RIGHT, 0.45)
        a_me = MathTex("T > 0", color=SECOND).scale(0.85).next_to(me.at + UP * 0.25, LEFT, 0.45)
        self.play(you.appear(), me.appear(), FadeIn(a_you), FadeIn(a_me), run_time=0.8)
        cue("Each of us just followed the light at c")
        self.play(you.turn.animate(rate_func=there_and_back).set_value(1.0),
                  me.turn.animate(rate_func=there_and_back).set_value(-1.0), run_time=1.2)
        # (no replay on "exactly as our postulate says": the picture holds
        # my answer, both walls lit, rear first, while we say so)
        cue("whether two things happen at the same time")
        self.play(you.turn.animate.set_value(1.0), me.turn.animate.set_value(-1.0),
                  a_you.animate(rate_func=there_and_back).scale(1.15),
                  a_me.animate(rate_func=there_and_back).scale(1.15), run_time=1.2)
        # the key term, as it is named (a label, not a sentence)
        term = MathTex(r"\text{relativity of simultaneity}", color=FG).scale(0.85).move_to(UP * 3.2)
        cue("This is called the relativity of simultaneity")
        self.play(FadeIn(term, shift=DOWN * 0.15), run_time=0.8)

        # our two spheres: each is the light at one moment. Both
        # spheres in the one train, as in the hook; they come apart, each into
        # its own picture, "my now" and "your now"; both run on at the same
        # speed to the rear arrival, an event we share: in yours the front
        # wall is lit with it, in mine it is still dark. Rejected: the two
        # replays one after the other, pulses of the zoom
        cue("What does this mean for our two spheres?")
        home = dict(zoom=wd.zoom.get_value(), cy=wd.cy.get_value(), elev=wd.elev.get_value(), camg=fx + 0.4)
        self.play(you.leave(), me.leave(), FadeOut(a_you), FadeOut(a_me), FadeOut(term), run_time=0.5)
        A1 = 0.5                            # still one sphere (R = 0.8 < the car's half height)
        wd.sphere.set_value(1.0)
        wd.rewind(A=-0.2, run_time=0.45)
        self.play(wd.camg.animate.set_value(home["camg"]), run_time=0.4, rate_func=smooth)
        both = ValueTracker(1.0)            # your sphere, round the lamp, in the same train

        def other(k):
            a, e = wd.A.get_value(), both.get_value()
            if a <= 0 or e < 0.01:
                return VGroup()
            x = wd.X.get_value()
            return w.car_sphere(k, x, C * a, x - L / 2, x + L / 2, opacity=e)
        wd.over.append(other)
        self.play(wd.A.animate.set_value(A1), run_time=0.75, rate_func=linear)

        # apart: mine up, yours down
        cue("Each one is the light at one moment")
        yo = World(self, obs=OBS, t0=cue.t0)
        load_state("S1Lamp", yo)
        for key in ("X", "L", "zoom", "cy", "elev", "dist", "yaw", "camg", "spacing", "walls", "lamp_on", "obs_alpha"):
            getattr(yo, key).set_value(getattr(wd, key).get_value())
        yo.ground0, yo.marks, yo.marks_on = wd.ground0, [], False
        yo.flash = dict(mode="train", fx=fx, vf=V, lock=True)
        yo.arate.set_value(0.0)
        yo.spd.set_value(0.0)
        yo.A_stop = None
        yo.A.set_value(A1)
        yo.gain.set_value(1.0)
        yo.sphere.set_value(1.0)
        yo.who.set_value(1.0)
        yo.badge_xy = np.array([-6.55, PANE_BOTTOM + 1.15, 0.0])
        yo.badge_on.set_value(0.0)
        yo.alpha.set_value(0.0)
        now_me = MathTex(r"\text{my now}", color=SECOND).scale(0.85).move_to([-5.0, PANE_TOP + 0.35, 0])
        now_you = MathTex(r"\text{your now}", color=ACCENT).scale(0.85).move_to([-5.0, PANE_BOTTOM + 0.35, 0])
        self.play(wd.cy.animate.set_value(PANE_TOP), yo.cy.animate.set_value(PANE_BOTTOM),
                  *[m for v in (wd, yo) for m in (v.zoom.animate.set_value(PANE_ZOOM),
                                                  v.elev.animate.set_value(PANE_ELEV))],
                  wd.camg.animate.set_value(fx + 1.2), yo.camg.animate.set_value(fx + V * A1),
                  yo.alpha.animate(rate_func=lambda a: min(1.0, 3 * a)).set_value(1.0),
                  both.animate(rate_func=lambda a: min(1.0, 3 * a)).set_value(0.0),
                  yo.badge_on.animate.set_value(1.0),
                  FadeIn(now_me, rate_func=squish_rate_func(smooth, 0.6, 1.0)), run_time=1.5, rate_func=smooth)
        wd.over.remove(other)

        # both run on, at the same speed, to the rear arrival
        cue("and your moment is not mine")
        tr, tf = wd.arrivals()
        ty = yo.arrivals()[0]
        RATE = 0.8
        self.play(FadeIn(now_you, run_time=0.5),
                  wd.A.animate(run_time=(tr + 0.01 - A1) / RATE, rate_func=linear).set_value(tr + 0.01),
                  yo.A.animate(run_time=(ty + 0.01 - A1) / RATE, rate_func=linear).set_value(ty + 0.01))
        # one after the other: each the light at its own now
        cue("So they are not the same light in two places at once")
        self.play(now_me.animate(rate_func=there_and_back).scale(1.2), run_time=1.1)
        cue("in two places at once")
        self.play(now_you.animate(rate_func=there_and_back).scale(1.2), run_time=1.1)
        # my front wall, at a moment of its own
        cue("But if each of us sees the light")
        self.play(FadeOut(now_me), FadeOut(now_you), run_time=0.5)
        self.play(wd.A.animate.set_value(tf + 0.02), run_time=max(1.2, cue.peek("a different moment") + 0.7 - self.time),
                  rate_func=linear)
        ask = ValueTracker(0.0)
        q1, q2 = speakers.badge_ask(wd, SECOND, ask), speakers.badge_ask(yo, ACCENT, ask)
        self.add(q1, q2)
        cue("do we still get the same measurements")
        self.play(ask.animate.set_value(1.0), run_time=0.6)
        # back to mine, its one sphere, which S1Algebra follows on
        cue("Do we still describe the same world")
        self.play(wd.A.animate.set_value(A1), yo.A.animate.set_value(A1), run_time=1.1, rate_func=smooth)
        self.play(yo.alpha.animate.set_value(0.0), yo.badge_on.animate.set_value(0.0), ask.animate.set_value(0.0),
                  *[getattr(wd, key).animate.set_value(home[key]) for key in ("zoom", "cy", "elev", "camg")],
                  run_time=1.2, rate_func=smooth)
        self.remove(q1, q2, yo.mob)
        cue.until("Let's first understand the delay itself")
        save_state("S1Why", wd)


class S1Algebra(ZoomScene):
    """Following the light, for the track: the replay stopped at each
    arrival; the light's way in gold and the wall's in coral on the track
    bed (at the marks' depth, so the lengths compare exactly), labelled;
    the equations in the band above, morphing to T = D v / c^2."""

    def construct(self):
        cue = Cues(self, "Let's first understand the delay itself")
        wd = World(self, obs=OBS, t0=cue.t0)
        load_state("S1Why", wd)
        ro = readout(r"v = 0.60\,c")
        self.add(ro)
        L = wd.L.get_value()
        h = L / 2
        cue("I know how fast everything moves")
        wd.rewind(A=-0.3, X=wd.flash["fx"], run_time=1.0)
        x_now = wd.X.get_value()
        wd.flash = dict(mode="track", fx=x_now + V * 0.3, vf=V)
        fx = wd.flash["fx"]
        tr, tf = wd.arrivals()
        wd.switch("track", cam_x=fx + 2.25, run_time=1.4,
                  extra=(wd.zoom.animate.set_value(1.0), wd.cy.animate.set_value(-1.3)))
        # each arrival leaves its mark on the track: D is then
        # the gap between two things on the ground. Each mark is made on its
        # words ("Let's mark the spot", "And we mark that spot too")
        wd.marks_on = True
        gates = {-1: ValueTracker(0.0), 1: ValueTracker(0.0)}
        wd.mark_gate = gates

        ann = ValueTracker(1.0)          # the annotations on the bed, faded at the end

        def ghost(k):
            if wd.A.get_value() <= 0 or ann.get_value() < 0.01:
                return VGroup()
            return w.ghost_train(k, fx, L, 0.3 * ann.get_value())

        def ways(k):
            a, e = wd.A.get_value(), ann.get_value()
            out = VGroup()
            if a <= 0 or e < 0.01:
                return out
            ar, af = min(a, tr), min(a, tf)
            out.add(w.bed_segment(k, fx - C * ar, fx, LIGHT, lane=0, opacity=e),
                    w.bed_segment(k, fx - h, fx - h + V * ar, ACCENT, lane=1, opacity=e))
            if a > tr:
                out.add(w.bed_segment(k, fx, fx + C * af, LIGHT, lane=0, opacity=e),
                        w.bed_segment(k, fx + h, fx + h + V * af, ACCENT, lane=1, opacity=e))
            return out

        wd.under += [ghost, ways]

        # the labels and spans are drawn every frame from the world, so they
        # stay on their lengths while the camera breathes
        held = {}

        def held_layer(k):
            out = VGroup()
            for build, al in held.values():
                a = al.get_value()
                if a > 0.01:
                    out.add(_fade(build(k, a), a) if a < 0.99 else build(k, a))
            return out
        wd.over.append(held_layer)

        def show(name, build):
            held[name] = (build, ValueTracker(0.0))
            return held[name][1].animate.set_value(1.0)

        def hide(name):
            return held[name][1].animate.set_value(0.0)

        def under_bed(k, x, lane):
            return k((x, w.Y_TRACK - 0.62 - 0.32 * lane, w.W))

        def lab(tex, colour, x, lane):
            m0 = MathTex(tex, color=colour).scale(0.72)
            return lambda k, a: m0.copy().move_to(under_bed(k, x, lane) + DOWN * 0.1 * (1 - a))

        def span_at(xa, xb, colour):
            return VGroup(Line(xa, xb, color=colour, stroke_width=3),
                          *[Line(x + DOWN * 0.12, x + UP * 0.12, color=colour, stroke_width=3)
                            for x in (xa, xb)])

        # the train's length, named before the light is followed
        top = w.Y_FLOOR + w.CAR_H + 0.22
        l_L0 = MathTex("L", color=ACCENT).scale(0.8)

        def length(k, a):                  # on the train's roof, wall to wall
            xt = wd.X.get_value()
            sp = span_at(k((xt - h, top, w.W)), k((xt + h, top, w.W)), ACCENT)
            return VGroup(sp, l_L0.copy().next_to(sp, UP, 0.12))
        cue("Let's call the train's length L")
        self.play(show("L", length), run_time=0.8)
        # its speed, as an arrow while it stands, gone once it moves
        cue("and its speed v")
        wd.v_len.set_value(3.0 * 0.6)
        self.play(wd.v_on.animate.set_value(1.0), run_time=0.6)

        # half the train, on the track: from where the rear wall was at the
        # flash to where the lamp flashed (and on to the front wall): the
        # stretch the two distances make up
        yH = w.Y_TRACK - 0.62 - 0.32 * 2
        l_h0 = MathTex(r"\tfrac{L}{2}", color=ACCENT).scale(0.72)

        def half(xa, xb):
            def build(k, a):
                sp = span_at(k((xa, yH, w.W)), k((xb, yH, w.W)), ACCENT)
                return VGroup(sp, l_h0.copy().next_to(sp, RIGHT, 0.15))   # beside it, above the safe line
            return build

        # the rear arrival: its mark is made as it happens
        cue("By the time the light reaches the rear wall")
        self.play(wd.A.animate.set_value(tr), wd.v_on.animate(rate_func=lambda a: smooth(min(1.0, 2.5 * a))).set_value(0.0),
                  run_time=tr + 0.3, rate_func=linear)
        xr = fx - C * tr
        cue("it has come some distance back")
        # the sphere gives way to its two ends, the gold ways;
        # where the lamp flashed, marked only now, where c T_r starts from
        self.play(show("ctr", lab(r"c\,T_r", LIGHT, (xr + fx) / 2, 0)),
                  wd.sphere.animate.set_value(0.0), wd.fmark.animate.set_value(1.0), run_time=0.6)
        cue("and the wall some distance forward")
        self.play(show("vtr", lab(r"v\,T_r", ACCENT, (fx - h + xr) / 2, 1)), run_time=0.6)
        cue("those two distances make up half the train")
        # room under the bed: the stage up a little
        self.play(show("hr", half(fx - h, fx)), wd.cy.animate.set_value(-1.1), run_time=0.7)
        eq_r = MathTex(r"c\,T_r", "+", r"v\,T_r", "=", r"\tfrac{L}{2}").scale(0.85)
        eq_r[0].set_color(LIGHT), eq_r[2].set_color(ACCENT), eq_r[4].set_color(ACCENT)
        eq_r.move_to(LEFT * 3.2 + UP * 2.75)
        self.play(Write(eq_r), run_time=1.2)
        cue("Let's mark the spot on the track")
        self.play(gates[-1].animate.set_value(1.0), run_time=0.6)

        # the front arrival
        cue("Toward the front, the light has to cover half the train")
        self.play(hide("hr"), show("hf", half(fx, fx + h)), run_time=0.7)
        self.play(wd.A.animate.set_value(tf), hide("L"), run_time=tf - tr, rate_func=linear)
        xf = fx + C * tf
        self.play(show("ctf", lab(r"c\,T_f", LIGHT, fx + h / 2, 0)),
                  show("vtf", lab(r"v\,T_f", ACCENT, (fx + h + xf) / 2, 1)), run_time=0.6)
        eq_f = MathTex(r"c\,T_f", "=", r"\tfrac{L}{2}", "+", r"v\,T_f").scale(0.85)
        eq_f[0].set_color(LIGHT), eq_f[2].set_color(ACCENT), eq_f[4].set_color(ACCENT)
        eq_f.move_to(RIGHT * 3.0 + UP * 2.75)
        cue("And we mark that spot too")
        self.play(gates[1].animate.set_value(1.0), run_time=0.6)
        self.play(Write(eq_f), run_time=1.2)

        # the distance between the arrivals, and the time
        cue("Put the two stretches of light end to end")
        yD = w.Y_TRACK - 0.62 - 0.32 * 2
        l_D0 = MathTex("D", color=FG).scale(0.8)

        def distance(k, a):                # under the bed, arrival to arrival
            sp = span_at(k((xr, yD, w.W)), k((xf, yD, w.W)), FG)
            return VGroup(sp, l_D0.copy().next_to(sp, RIGHT, 0.15))
        self.play(*[hide(n) for n in ("ctr", "vtr", "ctf", "vtf", "hf")], run_time=0.5)
        self.play(show("D", distance), run_time=0.7)
        eq_D = MathTex("D", "=", "c", r"\,(T_r + T_f)").scale(0.85).move_to(LEFT * 3.2 + UP * 1.6)
        cue("Call it D.")
        self.play(Write(eq_D), run_time=1.0)
        cue("And the time T between the two arrivals")
        eq_T = MathTex("T", "=", r"T_f - T_r").scale(0.85).move_to(RIGHT * 3.0 + UP * 1.6)
        self.play(Write(eq_T), run_time=1.0)

        # the algebra runs from "Solve each equation" into a pause of the
        # voice (audio_files/pauses.txt), one step at a time, each line held
        # to be read (math complete, not swiped)
        cue("Solve each equation for its time")

        def step(a_, b_, run_time=0.9, hold=0.5):
            self.play(TransformMatchingShapes(a_, b_), run_time=run_time)
            self.wait(hold)
        tr_s = MathTex(r"T_r = \frac{L}{2\,(c + v)}").scale(0.85).move_to(eq_r)
        tf_s = MathTex(r"T_f = \frac{L}{2\,(c - v)}").scale(0.85).move_to(eq_f)
        step(eq_r, tr_s)
        step(eq_f, tf_s)
        D2 = MathTex(r"D = \frac{L\,c^2}{c^2 - v^2}").scale(0.85).move_to(eq_D)
        T2 = MathTex(r"T = \frac{L\,v}{c^2 - v^2}").scale(0.85).move_to(eq_T)
        # each takes both times in: copies of them fly into the line
        self.play(TransformMatchingShapes(VGroup(eq_D, tr_s.copy(), tf_s.copy()), D2), run_time=1.0)
        self.wait(0.5)
        self.play(TransformMatchingShapes(VGroup(eq_T, tr_s.copy(), tf_s.copy()), T2), run_time=1.0)
        self.wait(0.5)
        self.play(FadeOut(tr_s), FadeOut(tf_s), D2.animate.move_to(LEFT * 3.2 + UP * 2.3),
                  T2.animate.move_to(RIGHT * 3.0 + UP * 2.3), run_time=0.8)
        T3 = MathTex(r"T = \frac{v}{c^2}\cdot\frac{L\,c^2}{c^2 - v^2}").scale(0.85).move_to(T2)
        step(T2, T3)
        res = MathTex(r"\boxed{T = \frac{D\,v}{c^2}}").scale(1.0).move_to(RIGHT * 3.0 + UP * 2.3)
        cue("[result] For me, the front wall lights up")
        self.play(TransformMatchingShapes(VGroup(T3, D2.copy()), res), run_time=1.2)
        # hand-off: the bed's annotations go, the result stays
        cue.until("Let's play with this a little", before=1.0)
        self.play(ann.animate.set_value(0.0), hide("D"), FadeOut(D2), wd.cy.animate.set_value(-1.3),
                  wd.obs_alpha.animate.set_value(1.0), run_time=0.9)
        wd.under.clear()
        wd.over.remove(held_layer)
        cue.until("Let's play with this a little")
        wd.mark_gate = None
        save_state("S1Algebra", wd)


RESULT_T = r"\boxed{T = \frac{D\,v}{c^2}}"


def result_T():
    return MathTex(RESULT_T).scale(1.0).move_to(RIGHT * 3.0 + UP * 2.3)


class S1Knobs(ZoomScene):
    """Playing with the result: the still frame when the front lights up, then
    the speed and the length varied one after the other. The picture stays at the moment the front
    wall lights up (just after it, so the front mark has settled), and each
    change is made to that frozen picture, which follows live: the train,
    its lit walls, both marks, D between them, and in coral the way the rear
    wall has gone since it lit up (v times the delay T: the delay made
    visible on the track). The speed is the arrow on the train (its length
    goes with v) and the readout; one change at a time:

      "Make it faster"      the arrow longer (0.60 c -> 0.68 c)
      "Longer"              the train longer (6 -> 7)
      "Slower"              the arrow shorter (0.40 c)
      "Shorter"             the train shorter (4)
    (one change per sentence)
      "shrink the train all the way down"   a train of no length: walls and
                            lamp at one place; rewound, the flash once: both
                            arrivals one event, one mark
      "the disagreement ... needs distance" the train we had, frozen again
      "We call something like that an event"  rewound to the rear wall's
                            arrival, its mark glowing
      "where our spheres leave a trace"  the arrival replayed with the
                            sphere: the light passes and is gone, the mark
                            stays

    The zoom stays fixed while the knobs turn (the claim is about sizes on
    the track). Rejected: a rewind and a run per change (cycles); the flash looping while the knobs turn; someone walking
    up to the mark (no observer figures after section 1); one more run of
    the flash in my picture before S1Panes (the train set
    moving again, which was not the point)."""

    def construct(self):
        cue = Cues(self, "Let's play with this a little")
        wd = World(self, obs=OBS, t0=cue.t0)
        load_state("S1Algebra", wd)
        res = result_T()
        ro = readout(r"v = 0.60\,c")
        self.add(res, ro)
        wd.marks_on = True
        wd.mark_gate = {-1: ValueTracker(1.0), 1: ValueTracker(1.0)}     # settled, not stamping
        fx = wd.flash["fx"]
        vk = ValueTracker(V)               # the speed knob
        Lk = ValueTracker(wd.L.get_value())   # the length knob
        DT = 0.3                           # held this long after the front arrival
        # S1Algebra stops right at the arrival: time runs on to
        # DT over the first second, where the train used to jump ahead
        dt0, t_open = wd.A.get_value() - (wd.L.get_value() / 2) / (C - V), self.time

        def held_for():
            return dt0 + (DT - dt0) * smooth(min(1.0, (self.time - t_open) / 1.0))
        frozen = ValueTracker(1.0)         # 1: the picture follows the knobs at the front arrival

        def knobs(dt):
            v, L = vk.get_value(), Lk.get_value()
            wd.flash["vf"] = v
            wd.L.set_value(L)
            wd.v_len.set_value(3.0 * v / C)
            if frozen.get_value() > 0.5:
                wd.arate.set_value(0.0)
                wd.A.set_value((L / 2) / (C - v) + held_for())
            wd.X.set_value(fx + v * wd.A.get_value())
        self.add_updater(knobs)
        knobs(0)

        def ends():
            v, h = vk.get_value(), Lk.get_value() / 2
            tr, tf = h / (C + v), h / (C - v)
            return fx - h + v * tr, fx + h + v * tf, tr, tf

        l_D0 = MathTex("D", color=FG).scale(0.75)
        dshow = ValueTracker(0.0)
        way = ValueTracker(0.0)            # the rear wall's way since it lit up
        way_glow = ValueTracker(0.0)

        def gap(k):                        # D, once both marks are down
            xr, xf, tr, tf = ends()
            if dshow.get_value() < 0.01 or wd.A.get_value() < tf or xf - xr < 0.25:
                return VGroup()
            y = w.Y_TRACK - 0.62
            a, b = k((xr, y, w.W)), k((xf, y, w.W))
            sp = VGroup(Line(a, b, color=FG, stroke_width=2.5),
                        *[Line(x + DOWN * 0.1, x + UP * 0.1, color=FG, stroke_width=2.5)
                          for x in (a, b)])
            g = VGroup(sp, l_D0.copy().next_to(sp, DOWN, 0.12))
            return _fade(g, dshow.get_value()) if dshow.get_value() < 0.99 else g

        def since(k):                      # coral: rear mark -> rear wall now
            e = way.get_value()
            xr, xf, tr, tf = ends()
            x_now = fx - Lk.get_value() / 2 + vk.get_value() * wd.A.get_value()
            if e < 0.01 or x_now - xr < 0.02 or wd.A.get_value() < tr:
                return VGroup()
            out = w.bed_segment(k, xr, x_now, ACCENT, lane=1, opacity=e)
            g = way_glow.get_value()
            if g > 0.01:
                out.add(w.bed_segment(k, xr, x_now, ACCENT, lane=1, width=16, opacity=0.4 * g))
            return out
        wd.under.append(since)
        wd.over.append(gap)

        lab_v, num, lab_c = speed_readout()
        at_num = num.get_corner(DL)

        def place(m):                      # its left end and foot stay where the readout had them
            m.shift(at_num - m.get_corner(DL))
            return m
        place(num)
        num.add_updater(lambda m: place(m.set_value(vk.get_value() / C)))
        self.remove(ro)
        self.add(lab_v, num, lab_c)

        # the frozen picture, framed once for all the changes to come; D is
        # part of the picture (the voice does not name it);
        # 0.77 and half a unit right keep the arrow's tip in frame at L = 7, 0.68 c
        self.play(wd.zoom.animate.set_value(0.77), wd.camg.animate.set_value(fx + 5.25),
                  wd.v_on.animate.set_value(1.0), way.animate.set_value(1.0),
                  dshow.animate.set_value(1.0), run_time=1.2, rate_func=smooth)
        # "the delay": the boxed T, then the coral way that shows it
        cue("Keep an eye on the delay")
        self.play(res.animate(rate_func=there_and_back).scale(1.08), run_time=1.0)
        cue("how far the rear wall has got since it lit up")
        self.play(way_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        # one change per sentence, each on its word
        cue("Make it faster")
        self.play(vk.animate.set_value(0.68 * C), run_time=1.2, rate_func=smooth)
        cue("Longer, and it grows again")
        self.play(Lk.animate.set_value(7.0), run_time=1.2, rate_func=smooth)
        cue("Slower, and it shrinks")
        self.play(vk.animate.set_value(0.40 * C), run_time=1.2, rate_func=smooth)
        cue("Shorter, and it shrinks even more")
        self.play(Lk.animate.set_value(4.0), run_time=1.2, rate_func=smooth)
        # a real train: the way shrinks to nothing (drawn at 0.004 c, which
        # already looks like zero; the readout gives the real speed)
        cue("at the speed of a real train")
        spd_ro = VGroup(lab_v, num, lab_c)
        real = readout(r"v = 0.0000001\,c")
        self.play(vk.animate.set_value(0.004 * C), run_time=1.6, rate_func=smooth)
        self.play(FadeOut(spd_ro, rate_func=squish_rate_func(smooth, 0.0, 0.5)),
                  FadeIn(real, rate_func=squish_rate_func(smooth, 0.5, 1.0)), run_time=0.5)

        # a train of no length: walls and lamp at one place, one mark
        cue("if we shrink the train all the way down")
        self.play(vk.animate.set_value(V), Lk.animate.set_value(0.03), wd.zoom.animate.set_value(1.5),
                  wd.camg.animate.set_value(fx + 0.4), way.animate.set_value(0.0),
                  dshow.animate.set_value(0.0),
                  FadeOut(real, rate_func=squish_rate_func(smooth, 0.0, 0.12)),     # one after the other
                  FadeIn(spd_ro, rate_func=squish_rate_func(smooth, 0.12, 0.25)),
                  run_time=2.4)
        cue("Both arrivals happen right there")
        frozen.set_value(0.0)
        wd.mark_gate = None
        wd.A.set_value(-0.35)
        # up to the flash at speed, then easing to a stop just after it: the
        # walls stay over the one mark they make
        self.play(wd.A.animate.set_value(0.0), run_time=0.35 / 1.25, rate_func=linear)
        self.play(wd.A.animate.set_value(0.04), run_time=0.6, rate_func=rate_functions.ease_out_cubic)

        # back to the train we had, frozen at its front arrival again
        cue("the disagreement about")
        frozen.set_value(1.0)
        wd.mark_gate = {-1: ValueTracker(1.0), 1: ValueTracker(1.0)}
        self.play(Lk.animate.set_value(6.0), wd.zoom.animate.set_value(1.0),
                  wd.camg.animate.set_value(fx + 2.25), dshow.animate.set_value(1.0),
                  wd.v_on.animate.set_value(0.0), run_time=1.6, rate_func=smooth)

        # "at one place, at one moment": the marks light up
        t1 = cue.peek("at one place, at one moment")

        def pulse(dt):
            a = (self.time - t1) / 1.4
            if 0.0 <= a:
                wd.mark_glow.set_value(0.8 * there_and_back(min(a, 1.0)))
            if a > 1.0:
                self.remove_updater(pulse)
        self.add_updater(pulse)
        # one arrival on its own: the rear wall's, the replay stopped on it
        cue("We call something like that an event")
        frozen.set_value(0.0)
        tr_ = 3.0 / (C + V)
        xr = fx - C * tr_
        wd.mark_gate = None
        self.play(wd.A.animate.set_value(tr_ - 0.6), dshow.animate.set_value(0.0), run_time=0.6)
        self.play(FadeOut(res), run_time=0.5)
        self.play(wd.A.animate.set_value(tr_ + 0.35), wd.zoom.animate.set_value(1.45),
                  wd.camg.animate.set_value(xr + 1.6),
                  run_time=max(1.0, min(3.0, cue.left("The light hitting the rear wall is one") - 0.05)),
                  rate_func=smooth)
        cue("The light hitting the rear wall is one")
        self.play(wd.mark_glow.animate(rate_func=there_and_back).set_value(0.7), run_time=1.0)
        # back to the question: do our pictures fit together
        # as one world? Moments are not shared, events are: the two of us,
        # the mark between us
        cue("And this brings us back to our question")
        you, me = speakers.pair(self, y=2.3, dx=4.0, h=1.0)
        self.play(you.appear(), me.appear(), you.turn.animate.set_value(1.0),
                  me.turn.animate.set_value(-1.0), run_time=0.8)
        cue("Our moments are not shared, but events are")
        mark_at = wd.cam()((xr, w.Y_TRACK - 0.36, w.W))
        self.play(you.point_at(mark_at), me.point_at(mark_at), run_time=0.7)
        cue("on where it happens and when")
        self.play(wd.mark_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        # whatever happens has to happen at the same spot: the hit replayed,
        # the sphere passing and leaving its mark
        cue("like the light hitting a wall")
        self.play(you.lower(), me.lower(), run_time=0.4)
        wd.sphere.set_value(1.0)
        self.play(wd.A.animate.set_value(tr_ - 0.9), run_time=0.6, rate_func=smooth)
        self.play(wd.A.animate.set_value(tr_ + 0.5), run_time=1.4, rate_func=linear)
        # we marked those spots already: the whole picture again, both marks
        cue("since we already marked the spots on the track")
        self.play(you.leave(), me.leave(), wd.zoom.animate.set_value(1.0),
                  wd.camg.animate.set_value(fx + 2.25), wd.A.animate.set_value(3.0 / (C - V) + DT),
                  run_time=1.4, rate_func=smooth)
        self.play(wd.mark_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        cue.until("Let's put our two pictures on top of each other")
        self.remove_updater(knobs)
        num.clear_updaters()
        wd.under.clear()
        wd.over.clear()
        save_state("S1Knobs", wd)


def speed_readout(v=0.6):
    # glyph for glyph where `readout` has them (the line hopped at the seam)
    ref = readout(r"v = 0.60\,c")[0]
    lab_v = MathTex("v =", color=SECOND).scale(0.8).move_to(ref[0:2])
    num = DecimalNumber(v, num_decimal_places=2, color=SECOND).scale(0.8)
    num.shift(ref[2:6].get_corner(DL) - num.get_corner(DL))
    lab_c = MathTex("c", color=SECOND).scale(0.8).move_to(ref[6])
    return VGroup(lab_v, num, lab_c)


PANE_TOP, PANE_BOTTOM, PANE_ZOOM, PANE_ELEV = 1.78, -1.78, 0.86, 14.0
FRONT_AT = 4.1                       # where both front marks sit on screen


class S1Panes(ZoomScene):
    """The two pictures over each other. First the train's picture: the
    flash replayed, the marks made at its two ends at once, the world
    stopped at that moment. Then it moves up into the upper pane, and the
    track's picture at the moment of the front arrival rises into the
    lower one, lined up at the front mark: the train the same size and the
    sleepers the same spacing in both (section 1's assumption), the front
    mark on the same division in both. The rear marks do not line up.
    (Section 2 gives the marks their observers' colours.)"""

    def construct(self):
        cue = Cues(self, "Let's put our two pictures on top of each other")
        top = World(self, obs=OBS, t0=cue.t0)
        load_state("S1Knobs", top)
        top.marks_on = True               # as S1Knobs left them (not in the saved state)
        top.sphere.set_value(0.0)
        ro = speed_readout()              # (the result box left in S1Knobs, at one wall)
        self.add(ro)
        # my single picture gives way; out of sight it becomes yours, already
        # at the moment the light reaches both walls
        self.play(FadeOut(ro), top.alpha.animate.set_value(0.0), run_time=0.6)
        top.rewind(A=-0.3, run_time=0.1)
        top.flash = None
        top.switch("train", run_time=0.1, extra=(top.me_tr.animate.set_value(0.0),
                                                  top.me_tn.animate.set_value(1.0)))
        # timed so that the front mark lands on a division of the track, as in
        # my picture below (the same spot of the same track)
        T = (top.L.get_value() / 2) / C
        x_now, sp = top.X.get_value(), w.SLEEPER
        hit0 = x_now + V * (0.3 + T) + 3.0
        pre = 0.3 + ((-(hit0 - top.ground0)) % sp) / V
        top.start_locked_train_flash(V, pre)
        A_end = T + 0.04
        top.A.set_value(A_end)
        self.wait(1 / 15)                  # one frame: the arrivals' marks are placed
        L = top.L.get_value()
        bot = World(self, obs=OBS, zoom=PANE_ZOOM, elev=PANE_ELEV, cy=-6.5, lamp=True, t0=cue.t0)
        tr, tf = (L / 2) / (C + V), (L / 2) / (C - V)
        bot.flash = dict(mode="track", fx=0.0, vf=V)
        bot.A.set_value(tf + 0.04)
        bot.marks_on = True
        front_b = V * tf + L / 2
        rear_b = V * tr - L / 2
        bot.camg.set_value(front_b - FRONT_AT / PANE_ZOOM)
        # no observer figures: each pane's corner marker says whose it is
        bot.badge_xy = np.array([-6.55, PANE_BOTTOM + 1.15, 0.0])   # where S2Lengths has it
        bot.badge_on.set_value(0.0)
        front_t = top.flash["hits"]["1"]
        rear_t = top.flash["hits"]["-1"]
        top.floor_y = 0.4
        top.cy.set_value(PANE_TOP)
        top.zoom.set_value(PANE_ZOOM)
        top.elev.set_value(PANE_ELEV)
        top.gain.set_value(0.0)            # held on the front mark while the panes are compared
        top.camg.set_value(front_t - FRONT_AT / PANE_ZOOM)
        self.play(top.alpha.animate.set_value(1.0), bot.cy.animate.set_value(PANE_BOTTOM),
                  bot.badge_on.animate.set_value(1.0), run_time=2.2, rate_func=smooth)

        # the rear marks
        def screen_mark(world, x):
            return world.cam()((x, w.Y_TRACK - 0.36, w.W))

        cue("But the rear marks do not line up")
        grow = ValueTracker(0.0)

        def drop():                        # held to both marks while the panes breathe
            g = grow.get_value()
            if g < 0.01:
                return VGroup()
            a, b = screen_mark(top, rear_t), screen_mark(bot, rear_b)
            return DashedLine(a, np.array([a[0], a[1] + g * (b[1] - a[1]), 0]), color=ACCENT,
                              stroke_width=3, dash_length=0.12).set_stroke(opacity=0.7)
        self.add(always_redraw(drop))
        self.play(grow.animate.set_value(1.0), run_time=0.6)
        self.play(top.mark_glow.animate(rate_func=there_and_back).set_value(1.0),
                  bot.mark_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.0)
        # your marks, made as the voice says so: your flash replayed
        cue("Your marks are made right at your train's two ends")
        grow.set_value(0.0)
        self.play(top.A.animate.set_value(-0.25), run_time=0.6, rate_func=smooth)
        self.play(top.A.animate.set_value(A_end),
                  run_time=max(1.0, cue.peek("since for you the light reaches both walls") + 0.5 - self.time),
                  rate_func=linear)
        self.play(grow.animate.set_value(1.0), run_time=0.5)
        cue("the train has moved on since the rear mark was made")
        moved = ValueTracker(0.0)
        x_rear_wall = rear_b + V * (tf + 0.04 - tr)

        def moved_on(k):
            m = moved.get_value()
            if m < 0.01:
                return VGroup()
            return w.bed_segment(k, rear_b, rear_b + m * (x_rear_wall - rear_b), ACCENT, lane=1)
        bot.under.append(moved_on)
        self.play(moved.animate.set_value(1.0), run_time=1.6)
        cue("so my rear mark sits further back on the track")
        self.play(bot.mark_glow.animate(rate_func=there_and_back).set_value(1.0), run_time=1.2)
        # a mark anyone can walk up to: the two of us, between the pictures,
        # pointing at the two rear marks
        cue("And a mark is something anyone can walk up to")
        you, me = speakers.pair(self, y=-0.25, dx=5.6, h=0.8)
        self.play(you.appear(), me.appear(), run_time=0.5)
        self.play(you.point_at(screen_mark(top, rear_t)), me.point_at(screen_mark(bot, rear_b)),
                  run_time=0.7)
        cue("It sits on one spot of the track, not on two")
        self.play(top.mark_glow.animate(rate_func=there_and_back).set_value(1.0),
                  bot.mark_glow.animate(rate_func=there_and_back).set_value(1.0),
                  grow.animate(rate_func=there_and_back).set_value(1.15), run_time=1.4)
        # the question: each picture's observer asks (the seam into S2Lengths)
        cue("So our two pictures do not describe the same world")
        self.play(you.leave(), me.leave(), run_time=0.6)
        ask = ValueTracker(0.0)
        self.add(speakers.badge_ask(top, ACCENT, ask), speakers.badge_ask(bot, SECOND, ask))
        self.play(ask.animate.set_value(1.0), run_time=0.6)
        cue.until("Where is the mistake?")
        save_state("S1PanesTop", top)
        save_state("S1PanesBottom", bot)


def _sphere(k, cx, R, a):
    """Light from a flash at (cx, Y_MID, 0), a time R/C later: its shell
    seen as the circle it makes on screen, and its ring on the ground."""
    centre = (cx, w.Y_MID, 0.0)
    s = k.scale(centre)
    # solid while it is a sphere one looks at; only a far-grown one thins out
    fade = a * math.exp(-max(0.0, R - 4.0) / 9.0)
    out = VGroup(Dot(k(centre), radius=0.07, color=LIGHT).set_opacity(a),   # where it was emitted
                 Circle(radius=R * s, color=LIGHT, stroke_width=10).move_to(k(centre))
                 .set_stroke(opacity=0.14 * fade),
                 Circle(radius=R * s, color=LIGHT, stroke_width=2.6).move_to(k(centre))
                 .set_stroke(opacity=0.85 * fade))
    hgt = w.Y_MID - w.Y_TRACK
    if R > hgt:
        rg = math.sqrt(R * R - hgt * hgt)
        pts = [k((cx + rg * math.cos(t), w.Y_TRACK, rg * math.sin(t)))
               for t in np.linspace(0, TAU, 73)]
        ring = VMobject(color=LIGHT, stroke_width=2.2).set_points_as_corners(pts)
        out.add(ring.set_stroke(opacity=0.5 * fade))
    return out


# --- the experiments inside the train ("bouncing a ball,
# swinging a pendulum, or pouring some water"), each behaving as at rest ----
PEND = (-1.35, -0.74, 1.05)         # the pendulum: x from the train's middle, z, length
POUR = (1.3, -0.66)                 # the glass under the tap: x from the middle, z


def _pendulum(k, xc, ang, a):
    """A pendulum hung from the ceiling, swung out by `ang` (radians)."""
    if a < 0.01:
        return VGroup()
    px, pz, ln = PEND
    top = (xc + px, w.Y_FLOOR + w.CAR_H - 0.12, pz)
    bob = (top[0] + ln * math.sin(ang), top[1] - ln * math.cos(ang), pz)
    s = k.scale(bob)
    out = VGroup(Line(k((top[0] - 0.09, top[1], pz)), k((top[0] + 0.09, top[1], pz)),
                      color=FG, stroke_width=3).set_opacity(0.8 * a),
                 Line(k(top), k(bob), color=FG, stroke_width=1.8).set_opacity(0.75 * a),
                 w.glow(k(bob), THIRD, 0.3 * s, strength=0.6 * a),
                 Dot(k(bob), radius=0.1 * s, color=THIRD).set_opacity(a))
    return out


def _pour(k, xc, level, flow, a):
    """A tap on the far wall over a glass on the floor: the glass filled to
    `level` (0..1), the stream on while `flow` > 0, falling straight down."""
    if a < 0.01:
        return VGroup()
    gx, gz = POUR
    x0, yb = xc + gx, w.Y_FLOOR
    hb, ht, hg = 0.11, 0.15, 0.42              # half widths at bottom and top, height
    yt = w.Y_FLOOR + 1.0                       # the tap's spout
    out = VGroup()
    out.add(Line(k((x0, yt + 0.06, -w.W)), k((x0, yt + 0.06, gz)), color=FG, stroke_width=4)
            .set_opacity(0.7 * a))
    out.add(Line(k((x0, yt + 0.06, gz)), k((x0, yt, gz)), color=FG, stroke_width=4)
            .set_opacity(0.7 * a))
    hl = hg * 0.85 * level
    if hl > 0.005:
        f = hl / hg
        wt = hb + (ht - hb) * f
        out.add(Polygon(k((x0 - hb, yb, gz)), k((x0 + hb, yb, gz)), k((x0 + wt, yb + hl, gz)),
                        k((x0 - wt, yb + hl, gz)), stroke_width=0)
                .set_fill(THIRD, opacity=0.45 * a))
    if flow > 0.01:
        out.add(Line(k((x0, yt, gz)), k((x0, yb + max(hl, 0.02), gz)), color=THIRD,
                     stroke_width=3.2).set_opacity(0.85 * a * min(1.0, flow)))
    out.add(VMobject().set_points_as_corners(
        [k((x0 - ht, yb + hg, gz)), k((x0 - hb, yb, gz)), k((x0 + hb, yb, gz)),
         k((x0 + ht, yb + hg, gz))]).set_stroke(FG, 2, opacity=0.7 * a).set_fill(opacity=0))
    return out


def _sphere_in(k, cx, R, a, y0, y1, g=0.0):
    """`_sphere`, drawn only between screen heights y0 and y1 (one of two
    pictures one above the other: its light stays in its own band)."""
    if a < 0.01:
        return VGroup()
    centre = (cx, w.Y_MID, 0.0)
    c, r = k(centre), R * k.scale(centre)
    # solid while it is a sphere one looks at; only a far-grown one thins out
    fade = a * math.exp(-max(0.0, R - 4.0) / 9.0)
    out = VGroup()
    if fade < 0.03:                # long gone; drawing it cost minutes a frame
        return out
    if y0 <= c[1] <= y1:
        out.add(Dot(c, radius=0.07, color=LIGHT).set_opacity(a))

    def edge(q):                    # 1 inside the band, falling to 0 over EDGE_FADE at its limits
        if abs(q[0]) > 7.6:         # off the frame's sides: not drawn (Cairo strokes it all, slowly)
            return 0.0
        return max(0.0, min(1.0, (q[1] - y0) / EDGE_FADE, (y1 - q[1]) / EDGE_FADE))

    def runs(pts):
        """Pieces of the curve inside the band, each with its opacity: one
        piece where it is fully inside, short ones where it fades out."""
        cur, ca = [], None
        for p in pts:
            e = round(edge(p) * 8) / 8
            if e <= 0:
                if len(cur) > 1:
                    yield cur, ca
                cur, ca = [], None
                continue
            if ca is not None and e != ca:
                if len(cur) > 1:
                    yield cur + [p], ca
                cur = [cur[-1]]
            cur.append(p)
            ca = e
        if len(cur) > 1:
            yield cur, ca
    circ = [c + r * np.array([math.cos(t), math.sin(t), 0.0]) for t in np.linspace(0, TAU, 241)]
    for run, e in runs(circ):
        out.add(VMobject().set_points_as_corners(run).set_stroke(LIGHT, 10 + 10 * g,
                                                                 opacity=(0.14 + 0.2 * g) * fade * e))
        out.add(VMobject().set_points_as_corners(run).set_stroke(LIGHT, 2.6 + 2.0 * g,
                                                                 opacity=fade * e))
    hgt = w.Y_MID - w.Y_TRACK
    if R > hgt:
        rg = math.sqrt(R * R - hgt * hgt)
        # only the part in front of the camera and near the frame: a ring
        # point behind the camera projects to absurd screen coordinates,
        # which Cairo then strokes for minutes
        pts = [(cx + rg * math.cos(t), w.Y_TRACK, rg * math.sin(t)) for t in np.linspace(0, TAU, 121)]
        ring = [k(q) if k.depth(q) > 1.0 else np.array([0.0, 99.0, 0.0]) for q in pts]
        ring = [q if abs(q[0]) < 30 else np.array([0.0, 99.0, 0.0]) for q in ring]
        for run, e in runs(ring):
            out.add(VMobject().set_points_as_corners(run).set_stroke(LIGHT, 2.2, opacity=0.5 * fade * e))
    return out
