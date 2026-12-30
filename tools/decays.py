# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: GPL-3.0-or-later

"""Decay spread against its reference (docs/validation.md: Decay spread): every mode at its own rate, summed one by one.

A render plays each mode as a crossfade of two decay rates √2 apart. Here each mode of the presets that use
`damping_spread` decays at exactly its own rate instead, on the samples of the carriers' tables, before the drive. For
each stretch of the sound it reports the level of the render's difference from that reference, relative to it, and how
much louder the render is.

    uv run python -m tools.decays [--write DIR]
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile

from brightwork_synth.carrier import table_rate
from brightwork_synth.cli import PRESETS, preset_text
from brightwork_synth.curve import faded, mapped
from brightwork_synth.patch import Patch, loads
from brightwork_synth.render import FAMILY, db
from brightwork_synth.spectrum import BINS_PER_HZ, cells_below_top, decay_draws, mode_bins
from brightwork_synth.voice import NoiseSpec, Source, gate, lines, tables, voice

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    type Floats = NDArray[np.float64]

STRETCHES_S = ((0.0, 0.2), (0.2, 1.0), (1.0, 2.0), (2.0, 4.0))


def spread(s: Source) -> NoiseSpec | None:
    """Return a source's modes if they decay at rates of their own, else None."""
    return s.spec if isinstance(s.spec, NoiseSpec) and s.spec.spread else None


def summed(s: Source, spec: NoiseSpec, t: Floats) -> Floats:
    """Return a source's modes at the times t, each decaying at its own rate, before its gate and its gain."""
    cells, _ = mode_bins(spec.seed, spec.spacing_hz)
    rates = np.exp(spec.spread * decay_draws(spec.seed, cells_below_top(spec.spacing_hz))[cells])
    bins, amps = lines(spec)
    shares = s.layout.windows(bins / BINS_PER_HZ)
    out = np.zeros(t.size)
    for k, a, rate, share in zip(bins, amps, rates, shares.T, strict=True):
        shape, wave = faded(s.shape, float(rate)), abs(a) * np.cos(2 * math.pi * k / BINS_PER_HZ * t + np.angle(a))
        for b in np.flatnonzero(share):
            out += share[b] * mapped(shape, s.subbands[b].stretch, s.subbands[b].compression).on(t) * wave
    return out


def played(s: Source, parts: list[Floats], t: Floats) -> Floats:
    """Return a source at the times t as a render plays it, before its gate and its gain."""
    out = np.zeros(t.size)
    for sb, part in zip(s.subbands, parts, strict=True):
        out += sb.env.on(t) * part[: t.size]
    return out


def both(p: Patch) -> tuple[Floats, Floats, int]:
    """Return the patch's sources as a render plays them and with every mode at its own rate, and their sample rate."""
    v = voice(p)
    rate = table_rate(FAMILY[p.output.sample_rate])
    n = math.floor(v.t_src * rate) + 1
    t = np.arange(n) / rate
    render, reference = np.zeros(n), np.zeros(n)
    tabs = tables(v, rate)
    for s in v.audible:
        factor = s.gain * gate(s, 0, n, rate)
        x = played(s, tabs[s.path], t)
        render += factor * x
        modes = spread(s)
        reference += factor * (summed(s, modes, t) if modes else x)
    return render, reference, rate


def measure(name: str, write: Path | None = None) -> str:
    """Return a preset's row, and write both its sounds to a directory if there is one."""
    p = loads(preset_text(name))
    render, reference, rate = both(p)
    cells = []
    for a, b in STRETCHES_S:
        x, r = (y[int(a * rate) : int(b * rate)] for y in (render, reference))
        cells.append(f"{db(rms(x - r) / rms(r)):.1f} dB, {db(rms(x) / rms(r)):+.2f} dB")
    if write is not None:
        for kind, y in (("render", render), ("reference", reference)):
            soundfile.write(write / f"{name} {kind}.wav", y, rate, subtype="FLOAT")
    return f"| `{name}` | " + " | ".join(cells) + " |"


def rms(x: Floats) -> float:
    """Return the root mean square."""
    return float(np.sqrt(np.mean(x * x)))


def main(argv: Sequence[str] | None = None) -> int:
    """Compare every preset whose decays are spread with its reference, and print the table."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", metavar="DIR", type=Path, help="write each render and its reference to this directory")
    args = ap.parse_args(argv)
    if args.write is not None:
        args.write.mkdir(parents=True, exist_ok=True)
    names = [name for name in PRESETS if any(spread(s) for s in voice(loads(preset_text(name))).audible)]
    out = sys.stdout
    out.write("| Difference, level | " + " | ".join(f"{a:g}–{b:g} s" for a, b in STRETCHES_S) + " |\n")
    out.write("| -- " * (len(STRETCHES_S) + 1) + "|\n")
    with ProcessPoolExecutor(min(len(names), os.cpu_count() or 1)) as pool:
        out.writelines(f"{row}\n" for row in pool.map(measure, names, itertools.repeat(args.write)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
