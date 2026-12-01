# How Can the Same Light Be in Two Places? — Manim source

This repository contains the Manim animation source for the Physical Intuition
video **How Can the Same Light Be in Two Places? | Special Relativity, Part 1**.

It includes every production animation scene from the video, together with the
shared drawing helpers and background needed to render them. Narration, audio,
the script, thumbnails, research notes, raw renders, archived drafts, and the
scenes of Part 2 are intentionally not included.

Earlier videos with their own repositories:
[Why Accelerating Charges Radiate](https://github.com/denisgisbrecht74/accelerating-charges-manim) and
[But Why Do Moving Charges Have a Magnetic Field?](https://github.com/denisgisbrecht74/magnetism-manim).

## Included scenes

In the order of the video:

| File | Scene classes | Content |
| --- | --- | --- |
| `scenes/h_hook.py` | `Intro` | The puzzle: one flash, two observers, two spheres of light |
| `scenes/s1_same_time.py` | `S1Ride`, `S1Light` | The principle of relativity; light moves at `c` for everyone |
| `scenes/s1_same_time.py` | `S1Lamp`, `S1Why`, `S1Algebra`, `S1Knobs`, `S1Panes` | Relativity of simultaneity: which wall is hit first, by how much, and the marks that disagree |
| `scenes/s2_short_trains.py` | `S2Lengths`, `S2Gamma`, `S2Pole` | Length contraction, and where things happen |
| `scenes/s2_short_trains.py` | `S2Clocks`, `S2Rule`, `S2Meeting` | Clocks out of step, time dilation, and when things happen |
| `scenes/s3_spacetime.py` | `S3Stack`, `S3Grids`, `S3TwoClocks`, `S3Strips`, `S3Lorentz`, `S3Answer` | Spacetime diagrams, the Lorentz transformation, and the light cone that answers the puzzle |
| `scenes/p1_conclusion.py` | `P1Found`, `P1End` | Conclusion and a look ahead |
| `scenes/checklist.py` | `A` to `F` | The where/when checklist: transparent overlays laid over the video |

`scenes/s3_recap.py` holds the hook's two pictures for the end of `S3Answer`.
A `section N` in the comments refers to the files: 1 is `s1_same_time.py`, 2 is
`s2_short_trains.py`, 3 is `s3_spacetime.py`.

The supporting modules are `theme.py` (colours, type, the scene base),
`world.py` (the camera and the drawing of train, track, light, and observers),
`stage3d.py` (the live train-and-track stage), `spacetime.py` (events,
worldlines, and boosts), `speakers.py` (the two observers as speakers),
`narration.py` (voice timing), and `sfx.py` (a log of events for the sound
effects).

## How the animations work

### The stage

The train stage is one live world. `World` in `stage3d.py` keeps its state
(train, flash, camera, observer) in `ValueTracker`s, and the whole picture is
redrawn every frame through a small pinhole camera. A scene only changes the
state, so the stage plays as one continuous shot. While lengths are compared
the camera looks straight at the stage, so everything along the direction of
motion at one depth is drawn at one scale.

The camera carries the observer: in the track's picture it stands by the track,
in the train's it rides along. In both pictures light runs at the same `c`
around its own observer's centre.

### Spacetime diagrams

The diagram is built from the stage itself: each moment leaves a copy of the
picture behind, and the copies stack up. After that everything on it is
computed from events. Worldlines, slices of simultaneity, and measured lengths
are boosted point by point with the Lorentz transform at the observer's current
speed, so turning the observer moves every line while the events stay the same.

### The light cone

`ConeView` draws the flash's cone in `(ct, x, z)`. A level slice cuts it in a
circle, the other observer's tilted slice cuts the same cone in an ellipse
stretched by `gamma`, and read in that observer's frame the ellipse is a circle
again. Both spheres of the opening puzzle are slices of one cone.

### Voice timing

Every beat in the video waits for its words in the recorded narration, through
`narration.py`. The recording and its transcript are **not** part of this
repository; `cue_times.json` holds only the time of each phrase a scene waits
for, so at 30 fps the scenes render with the timing of the video (at lower frame
rates beats can land a fraction of a second apart).

### Scene seams

Most scenes open exactly where the previous one ended. The stage states at
those cuts are in `states/`, so each scene can be rendered on its own and in
any order. To write new ones after a change, render with `SAVE_STATE=1` at
30 fps, in the order of the video.

## Installation

The source was rendered with Python 3.13 and Manim Community 0.21.0. Manim also
requires its normal system dependencies, including FFmpeg and a LaTeX
installation. See the [Manim installation guide](https://docs.manim.community/en/stable/installation.html)
if you do not already have them.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Rendering

Run these commands from the repository root. Replace `-ql` with `-qk --fps 30`
for the quality of the video. The scenes are long and redraw the whole stage
every frame, so rendering is slow; start with `-ql`.

```bash
manim -ql scenes/h_hook.py Intro

manim -ql scenes/s1_same_time.py \
  S1Ride S1Light S1Lamp S1Why S1Algebra S1Knobs S1Panes

manim -ql scenes/s2_short_trains.py \
  S2Lengths S2Gamma S2Pole S2Clocks S2Rule S2Meeting

manim -ql scenes/s3_spacetime.py \
  S3Stack S3Grids S3TwoClocks S3Strips S3Lorentz S3Answer

manim -ql scenes/p1_conclusion.py P1Found P1End

manim -ql -t scenes/checklist.py A B C D E F    # transparent overlays
```

Three things are added in the edit and are not in the renders: the intro's
short clips of later scenes (over the empty end of `Intro`), the checklist
overlays, and the preview of Part 2 inside the card of `P1End`.

## Scope and accuracy

These scenes are explanatory visualizations of special relativity in flat
spacetime, with motion along one direction. Events, worldlines, slices, and
sphere centres are computed from the exact Lorentz transform, with light at the
same `c` (1.6 screen units per second) in every picture.

Until length contraction is introduced, the train is drawn equally long in both
pictures, as the argument assumes at that point; the marks that then disagree
are the subject of the following scenes. The ball thrown off the train in
`S1Light` is drawn with everyday-speed addition. The numbers used in each scene
are in its docstring.

## License

Copyright (c) 2026 Physical Intuition.

Unless otherwise noted, the contents of this repository are available under
the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
License](LICENSE) ([license summary](https://creativecommons.org/licenses/by-nc-sa/4.0/)).

You may share and adapt the material for noncommercial purposes, provided that
you credit Physical Intuition, link to this repository and the license, state
whether you made changes, and distribute adaptations under the same license.
Commercial use requires separate permission from Physical Intuition.

This license applies only to the contents of this repository. The original
video, narration, channel identity, thumbnails, and rendered media are not part
of this repository and remain separately copyrighted.
