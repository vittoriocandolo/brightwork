# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: GPL-3.0-or-later

"""How recorded cymbals decay with frequency (docs/validation.md: Recorded cymbals), and the presets measured alike.

The recordings are in the public domain (CC0): the loudest overhead hits of Virtuosity Drums' crash, ride and flat ride,
and hits on the suspended cymbals of the Versilian Community Sample Library, at the commits pinned here. In each band,
half an octave wide, T60 is the time to fall 60 dB at the rate of the first 25 dB, from 0.12 s after the strike or the
band's peak in the first second if later, stopping 8 dB above the background noise. A cymbal's T60 is the median over
its recordings, and the law the best fit of a level T60 up to one frequency and a power of the frequency above it.

    mkdir recordings
    uv run python -m tools.recordings --urls | (cd recordings && xargs -n 1 -P 6 curl -sfLO)
    uv run python -m tools.recordings recordings
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import soundfile
from scipy.signal import butter, sosfiltfilt

from brightwork_synth.cli import preset_text
from brightwork_synth.patch import loads
from brightwork_synth.render import render

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    type Floats = NDArray[np.float64]

GITHUB = "https://raw.githubusercontent.com"
DRUMS = f"{GITHUB}/sfzinstruments/virtuosity_drums/9f04cf9a734527edfbb0a4eee1f674e45bbf71bc/Samples/oh"
VCSL = f"{GITHUB}/sgossner/VCSL/7f9e4b50cf48d03092cbcb8091c77bc67cd81409/Idiophones/Struck%20Idiophones"
RECORDINGS = {
    "Crash": [f"{DRUMS}/crash/oh_crash_crash_vl3_rr{i}.flac" for i in range(1, 5)],
    "Ride": [f"{DRUMS}/ride/oh_ride_ride_vl3_rr{i}.flac" for i in range(1, 5)],
    "Flat ride": [f"{DRUMS}/flatride/oh_flatride_ride_vl3_rr{i}.flac" for i in range(1, 5)],
    "Ride bell": [f"{DRUMS}/ride/oh_ride_bell_vl3_rr{i}.flac" for i in range(1, 4)],
    "Flat ride, crashed": [f"{DRUMS}/flatride/oh_flatride_crash_vl4.flac"],
    "Suspended cymbal 1, fff": [f"{VCSL}/Suspended%20Cymbal%201/susCymb1_hit_fff1.wav"],
    "Suspended cymbal 1, stick, f": [f"{VCSL}/Suspended%20Cymbal%201/susCymb1_hit_stick_f1.wav"],
    "Suspended cymbal 2, fff": [f"{VCSL}/Suspended%20Cymbal%202/susCymb2_hit_fff1.wav"],
    "Suspended cymbal 2, stick, mf": [f"{VCSL}/Suspended%20Cymbal%202/susCymb2_hit_stick_mf1.wav"],
}
PRESETS = ("crash", "trance-crash", "ride", "house-ride", "trance-ride", "wash")
BANDS_HZ = (354, 500, 707, 1000, 1414, 2000, 2828, 4000, 5657, 8000, 11314, 14000)
SHOWN_HZ = (500, 1000, 2000, 4000, 8000, 11314)
QUARTER_OCTAVE = 2**0.25  # a band's edges lie this far either side of its centre
STEP_S = 0.01  # between two values of a level
WINDOW_S = 0.1  # each of which averages this long
START_S = 0.12  # the stick's own sound is over
PEAK_S = 1.0  # a band peaks before this
FALL_DB = 25.0
ABOVE_NOISE_DB = 8.0
SHORTEST = 8  # values of a level that a rate is fitted to, at least


class Law(NamedTuple):
    """T60 seconds up to `start_hz`, then falling as the frequency to −`power`; the bands lie `off` times away."""

    t60_s: float
    start_hz: float
    power: float
    off: float


def onset(x: Floats, rate: int) -> Floats:
    """Cut a mono sound to start 2 ms before its power first passes −30 dB of its peak."""
    power = np.convolve(x * x, np.ones(48) / 48, "same")
    return x[max(int(np.argmax(power > power.max() * 1e-3)) - int(0.002 * rate), 0) :]


def level_db(x: Floats, rate: int, centre_hz: float) -> Floats:
    """Return the level of one band, averaged over WINDOW_S, every STEP_S."""
    edges = [centre_hz / QUARTER_OCTAVE, min(centre_hz * QUARTER_OCTAVE, 0.49 * rate)]
    pad = rate // 10
    y = sosfiltfilt(butter(3, edges, "band", fs=rate, output="sos"), np.pad(x, pad))[pad:-pad]
    w = int(WINDOW_S * rate)
    total = np.concatenate(([0.0], np.cumsum(np.pad(y * y, (w // 2, w - w // 2)))))
    mean = np.maximum((total[w:] - total[:-w]) / w, 0.0)[: x.size]  # rounding can leave a silence below 0
    return np.asarray(10 * np.log10(mean[:: int(STEP_S * rate)] + 1e-15))


def t60_s(level: Floats) -> float:
    """Return the time to fall 60 dB at the rate of the first FALL_DB, or NaN for a level that does not show it."""
    start = max(int(np.argmax(level[: int(PEAK_S / STEP_S)])), int(START_S / STEP_S))
    noise = float(np.median(level[-100:-20]))
    low = np.flatnonzero(level[start:] < max(level[start] - FALL_DB, noise + ABOVE_NOISE_DB))
    end = start + int(low[0]) if low.size else level.size - 30
    if end - start <= SHORTEST:
        return math.nan
    slope = np.polyfit(np.arange(start, end) * STEP_S, level[start:end], 1)[0]
    return float(-60 / slope)


def decays(x: Floats, rate: int) -> Floats:
    """Return a sound's T60 in every band."""
    cut = onset(x, rate)
    return np.array([t60_s(level_db(cut, rate, f)) for f in BANDS_HZ])


def law(t60: Floats) -> Law | None:
    """Fit T60 over the bands: level up to a frequency, then falling as a power of it; None if none fits falling."""
    f, y = np.array(BANDS_HZ)[~np.isnan(t60)], np.log(t60[~np.isnan(t60)])
    fits = []
    for start in np.geomspace(400, 8000, 60):
        above = np.maximum(np.log(f / start), 0.0)
        a = np.column_stack((np.ones_like(above), -above))
        c = np.linalg.lstsq(a, y, rcond=None)[0]
        if c[1] > 0:
            fits.append(Law(math.exp(c[0]), float(start), float(c[1]), math.exp(np.std(y - a @ c))))
    return min(fits, key=lambda fit: fit.off, default=None)


def row(name: str, t60: Floats) -> str:
    """Write one line of the table: T60 at SHOWN_HZ, then the law."""
    fit = law(t60)
    cells = [f"{t60[BANDS_HZ.index(f)]:.1f}" for f in SHOWN_HZ]
    words, off = "none fits", ""
    if fit:
        words = f"{fit.t60_s:.1f} s to {fit.start_hz / 1000:.1f} kHz, then f^−{fit.power:.2f}"
        off = f"×{fit.off:.2f}"
    return "| " + " | ".join([name, *cells, words, off]) + " |\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Measure the recordings in a folder and the long presets, and print the table."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", type=Path, help="where the recordings are")
    ap.add_argument("--urls", action="store_true", help="print the recordings' addresses instead")
    args = ap.parse_args(argv)
    out = sys.stdout
    if args.urls:
        out.writelines(f"{url}\n" for urls in RECORDINGS.values() for url in urls)
        return 0
    if args.folder is None:
        ap.error("name the folder the recordings are in, or ask for their --urls")
    out.write("| T60, s, at | " + " | ".join(f"{f / 1000:.3g} kHz" for f in SHOWN_HZ) + " | Law | Off |\n")
    out.write("| -- " * (len(SHOWN_HZ) + 3) + "|\n")
    for name, urls in RECORDINGS.items():
        takes = []
        for url in urls:
            x, rate = soundfile.read(args.folder / url.rsplit("/", 1)[1], always_2d=True)
            takes.append(decays(x.sum(axis=1), rate))
        out.write(row(name, np.nanmedian(takes, axis=0)))
    for name in PRESETS:
        p = loads(preset_text(name))
        out.write(row(f"`{name}`", decays(render(p)[0].astype(float), p.output.sample_rate)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
