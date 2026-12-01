"""The voice's timing, so a scene waits for its words (every beat starts when
the voice names it).

`cue_times.json` holds the time, in seconds of the recorded narration, of
every phrase the scenes wait for (the recording and its transcript are not
part of this repository). A scene names the phrase its first beat belongs
to; every later beat waits for its own phrase:

    class S1Lamp(ZoomScene):
        def construct(self):
            cue = Cues(self, "first words of the scene")
            ...
            cue("the next phrase")          # wait until those words start
            self.play(FadeIn(test))
            ...
            run = cue.left("another phrase")    # fit a run_time into a gap
            cue.until("first words of the next scene")

Phrases are searched forward from the previous cue, so a phrase that recurs
later in the video is found in the right place. Time runs from the scene's
first phrase, so a scene's length is its stretch of the audio and the edit
is the scenes laid end to end on the voice. `CUE_LOG=1` prints each cue's
slack; "LATE" means the beat before it runs too long.
"""

import json
import os
from pathlib import Path

_TIMES = json.loads((Path(__file__).resolve().parent / "cue_times.json").read_text())
LEAD = 0.25            # a beat starts this much before its word is heard


def find(phrase, after=0.0):
    """Start time (s) of `phrase` at or after `after`."""
    for t in _TIMES.get(phrase, ()):
        if t >= after - 0.05:
            return t
    raise KeyError(f"cue_times.json: no {phrase!r} after {after:.1f} s")


class Cues:
    """Waits a scene until the narration reaches a phrase. Time 0 of the
    scene is its first phrase (minus LEAD)."""

    def __init__(self, scene, first, lead=LEAD):
        self.scene = scene
        self.lead = lead
        self.t0 = find(first) - lead
        self.last = self.t0 + lead
        self.log = [(first, 0.0)]
        self.scheduled = []            # beats started by updaters (scene times)
        import sfx                     # the scene's sound effects are logged from here on
        sfx.begin(scene, self.t0)

    def at(self, phrase):
        """Scene time at which `phrase` starts (minus LEAD)."""
        t = find(phrase, self.last)
        self.last = t
        return t - self.lead - self.t0

    def peek(self, phrase):
        """Scene time of `phrase` (minus LEAD), without moving the search
        position — for a steady physics rate that has to arrive at a later
        beat exactly (the next `cue` still finds its own phrase)."""
        return find(phrase, self.last) - self.lead - self.t0

    def __call__(self, phrase):
        target = self.at(phrase)
        now = self.scene.time
        self.log.append((phrase, target))
        if os.environ.get("CUE_LOG"):
            print(f"[cue] {self.t0 + self.lead + target:7.2f}  slack {target - now:+5.1f}  {phrase}")
        if target > now + 1e-3:
            self.scene.wait(target - now)
        elif now - target > 0.3:
            print(f"[cue] LATE by {now - target:.1f}s for {phrase!r}")

    def until(self, phrase, before=0.0):
        """Wait until `before` seconds ahead of `phrase` — for a scene's
        closing hand-off, which should end as the next scene's words begin."""
        target = find(phrase, self.last) - self.lead - self.t0 - before
        now = self.scene.time
        self.log.append((phrase, target))
        if os.environ.get("CUE_LOG"):
            print(f"[cue] {self.t0 + self.lead + target:7.2f}  slack {target - now:+5.1f}  END {phrase}")
        if target > now + 1e-3:
            self.scene.wait(target - now)
        elif now - target > 0.3:
            print(f"[cue] LATE by {now - target:.1f}s for the end at {phrase!r}")

    def schedule(self, phrase):
        """Like `peek`, for a beat an updater starts at that time while a
        long animation runs."""
        t = self.peek(phrase)
        self.scheduled.append(t)
        return t

    def left(self, phrase):
        """Seconds left until `phrase`, for fitting a run_time into a gap."""
        return max(0.1, find(phrase, self.last) - self.lead - self.t0 - self.scene.time)
