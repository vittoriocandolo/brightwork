# The presets

<!-- Written by docs/build.py from the shipped presets; edit those, then run it. -->

Every preset is a complete starting patch: `brightwork init NAME -o NAME.toml`. They are matched in loudness and share
one output setting, so any of them combine into one kit. Each sound below is the preset as it ships, seed 1, take 1, as
`brightwork render` writes it. [The user guide](guide.md) says what to try on each.

| Preset | Length to −40 dB | Centroid | Loudness | Peak | Drive headroom |
| -- | -- | -- | -- | -- | -- |
| [closed](#closed) | 89 ms | 11.3 kHz | −32.8 LUFS | −7.9 dBFS | 25.7 dB |
| [open](#open) | 795 ms | 10.1 kHz | −32.6 LUFS | −15.2 dBFS | 34.3 dB |
| [pedal](#pedal) | 43 ms | 7.0 kHz | −32.1 LUFS | −7.9 dBFS | 28.2 dB |
| [crash](#crash) | 1587 ms | 5.4 kHz | −32.5 LUFS | −11.9 dBFS | 32.2 dB |
| [ride](#ride) | 2890 ms | 5.4 kHz | −32.5 LUFS | −14.3 dBFS | 35.4 dB |
| [bell](#bell) | 2973 ms | 1.1 kHz | −32.5 LUFS | −19.8 dBFS | any |
| [analog](#analog) | 49 ms | 7.5 kHz | −33.3 LUFS | −6.3 dBFS | 14.7 dB |
| [shaker](#shaker) | 106 ms | 7.8 kHz | −32.6 LUFS | −10.3 dBFS | 29.8 dB |
| [tambourine](#tambourine) | 220 ms | 7.5 kHz | −32.4 LUFS | −13.1 dBFS | 33.5 dB |
| [offbeat](#offbeat) | 440 ms | 12.3 kHz | −32.5 LUFS | −13.1 dBFS | 30.9 dB |
| [tight](#tight) | 47 ms | 10.4 kHz | −33.1 LUFS | −6.4 dBFS | 24.3 dB |
| [dead](#dead) | 86 ms | 4.4 kHz | −33.0 LUFS | −8.3 dBFS | 28.5 dB |
| [wash](#wash) | 4127 ms | 4.5 kHz | −32.6 LUFS | −19.4 dBFS | 41.7 dB |
| [house-open](#house-open) | 566 ms | 9.3 kHz | −32.6 LUFS | −12.3 dBFS | 33.5 dB |
| [house-ride](#house-ride) | 1338 ms | 5.7 kHz | −32.5 LUFS | −13.0 dBFS | 34.4 dB |
| [house-tamb](#house-tamb) | 80 ms | 7.8 kHz | −32.1 LUFS | −10.4 dBFS | 29.8 dB |
| [shaker-16](#shaker-16) | 58 ms | 8.8 kHz | −32.9 LUFS | −7.7 dBFS | 27.1 dB |
| [top](#top) | 144 ms | 10.6 kHz | −32.7 LUFS | −9.7 dBFS | 28.8 dB |
| [trance-crash](#trance-crash) | 2222 ms | 6.3 kHz | −32.4 LUFS | −15.7 dBFS | 35.5 dB |
| [trance-ride](#trance-ride) | 2213 ms | 6.7 kHz | −32.5 LUFS | −16.1 dBFS | 35.6 dB |
| [analog-open](#analog-open) | 396 ms | 7.7 kHz | −32.6 LUFS | −13.8 dBFS | 25.3 dB |
| [analog-cymbal](#analog-cymbal) | 1089 ms | 5.4 kHz | −32.6 LUFS | −16.6 dBFS | 25.5 dB |
| [machine-closed](#machine-closed) | 64 ms | 8.5 kHz | −32.6 LUFS | −11.3 dBFS | 30.0 dB |
| [machine-open](#machine-open) | 388 ms | 8.2 kHz | −32.5 LUFS | −16.4 dBFS | 34.3 dB |
| [half-open](#half-open) | 386 ms | 8.7 kHz | −32.6 LUFS | −12.6 dBFS | 31.8 dB |
| [sizzle](#sizzle) | 3156 ms | 7.7 kHz | −32.8 LUFS | −16.0 dBFS | 35.8 dB |
| [china](#china) | 1143 ms | 4.4 kHz | −32.6 LUFS | −9.5 dBFS | 31.1 dB |
| [splash](#splash) | 590 ms | 7.1 kHz | −32.4 LUFS | −12.1 dBFS | 32.0 dB |

## closed

A closed hi-hat: plates of modes 14 Hz apart over 6–16 kHz, and a stick tick.

[Listen: closed.wav](audio/closed.wav)

![closed: level over time and spectrum](figures/closed.svg)

## open

The open hat: the same plates ringing for 1.3 s, with chatter 0.25.

[Listen: open.wav](audio/open.wav)

![open: level over time and spectrum](figures/open.svg)

## pedal

The foot's chick: plates closing, with a lower chick in 0.9–6 kHz.

[Listen: pedal.wav](audio/pedal.wav)

![pedal: level over time and spectrum](figures/pedal.svg)

## crash

A crash: modes from 400 Hz, highs decaying faster (damping 0.9), rising after the strike (bloom 0.4).

[Listen: crash.wav](audio/crash.wav)

![crash: level over time and spectrum](figures/crash.svg)

## ride

A ride: a stick ping over a sustained modal tail.

[Listen: ride.wav](audio/ride.wav)

![ride: level over time and spectrum](figures/ride.svg)

## bell

A ride's bell: a few strong sine partials, long, at a definite pitch.

[Listen: bell.wav](audio/bell.wav)

![bell: level over time and spectrum](figures/bell.svg)

## analog

A closed hat of six square oscillators through a band.

[Listen: analog.wav](audio/analog.wav)

![analog: level over time and spectrum](figures/analog.svg)

## shaker

One stroke of a shaker: fine grains rattling against the shell, larger beads clicking over them.

[Listen: shaker.wav](audio/shaker.wav)

![shaker: level over time and spectrum](figures/shaker.svg)

## tambourine

A headless tambourine: jingles ringing from the strike, then rattling as they settle.

[Listen: tambourine.wav](audio/tambourine.wav)

![tambourine: level over time and spectrum](figures/tambourine.svg)

## offbeat

An open hat over 8–18 kHz, higher and shorter than the open hat, with chatter 0.12.

[Listen: offbeat.wav](audio/offbeat.wav)

![offbeat: level over time and spectrum](figures/offbeat.svg)

## tight

A closed hat over 5.5–14 kHz, shorter and a little lower than the closed hat.

[Listen: tight.wav](audio/tight.wav)

![tight: level over time and spectrum](figures/tight.svg)

## dead

A damped hat over 2.5–10 kHz with damping 2, its highs decaying almost at once.

[Listen: dead.wav](audio/dead.wav)

![dead: level over time and spectrum](figures/dead.svg)

## wash

A ride struck with a soft mallet: its highs rise after the strike (bloom 0.6) and ring for seconds.

[Listen: wash.wav](audio/wash.wav)

![wash: level over time and spectrum](figures/wash.svg)

## house-open

An open hat over 4.5–15 kHz, lower and longer than offbeat, with chatter 0.3.

[Listen: house-open.wav](audio/house-open.wav)

![house-open: level over time and spectrum](figures/house-open.svg)

## house-ride

A ride: a ping at 3.5–11 kHz over a short modal tail.

[Listen: house-ride.wav](audio/house-ride.wav)

![house-ride: level over time and spectrum](figures/house-ride.svg)

## house-tamb

A short tambourine stroke: jingles ringing, then a short rattle.

[Listen: house-tamb.wav](audio/house-tamb.wav)

![house-tamb: level over time and spectrum](figures/house-tamb.svg)

## shaker-16

A short shaker stroke for sixteenths.

[Listen: shaker-16.wav](audio/shaker-16.wav)

![shaker-16: level over time and spectrum](figures/shaker-16.svg)

## top

A closed hat whose plates rattle.

[Listen: top.wav](audio/top.wav)

![top: level over time and spectrum](figures/top.svg)

## trance-crash

A long crash over 0.5–19 kHz, its highs rising after the strike (bloom 0.6).

[Listen: trance-crash.wav](audio/trance-crash.wav)

![trance-crash: level over time and spectrum](figures/trance-crash.svg)

## trance-ride

A ride: a modal tail over 0.9–18 kHz and a ping at 4–12 kHz.

[Listen: trance-ride.wav](audio/trance-ride.wav)

![trance-ride: level over time and spectrum](figures/trance-ride.svg)

## analog-open

The six squares of analog, open.

[Listen: analog-open.wav](audio/analog-open.wav)

![analog-open: level over time and spectrum](figures/analog-open.svg)

## analog-cymbal

The six squares of analog as a cymbal, through a wider band.

[Listen: analog-cymbal.wav](audio/analog-cymbal.wav)

![analog-cymbal: level over time and spectrum](figures/analog-cymbal.svg)

## machine-closed

A closed hat stored in 6 bits at 32 kHz, its decay the damper.

[Listen: machine-closed.wav](audio/machine-closed.wav)

![machine-closed: level over time and spectrum](figures/machine-closed.svg)

## machine-open

An open hat stored in 6 bits at 32 kHz, its rounding error growing against the fading tail.

[Listen: machine-open.wav](audio/machine-open.wav)

![machine-open: level over time and spectrum](figures/machine-open.svg)

## half-open

A half-open hat: its plates slapping as they touch.

[Listen: half-open.wav](audio/half-open.wav)

![half-open: level over time and spectrum](figures/half-open.svg)

## sizzle

A ride with rivets buzzing against the plate through its tail.

[Listen: sizzle.wav](audio/sizzle.wav)

![sizzle: level over time and spectrum](figures/sizzle.svg)

## china

A china over 0.7–14 kHz with damping 1.1, its plates slapping (chatter 0.35).

[Listen: china.wav](audio/china.wav)

![china: level over time and spectrum](figures/china.svg)

## splash

A splash: modes 34 Hz apart over 1.5–18 kHz.

[Listen: splash.wav](audio/splash.wav)

![splash: level over time and spectrum](figures/splash.svg)
