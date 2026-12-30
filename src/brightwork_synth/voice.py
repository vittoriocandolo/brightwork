# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: GPL-3.0-or-later

"""The sources, their sub-bands, chatter, the damper and the drive as pure functions of time (docs/design.md).

    x(t) = Σ_j g_j D(t) G_j(t) Σ_b e_j(τ_jb(t)) c_jb(t),    y(t) = S_α(x(t))

c_jb is sub-band b of source j's carrier, interpolated from its table; e_j∘τ_jb is the source's shape on the sub-band's
time map, itself a Hermite curve (`curve.mapped`); G_j = 1 − d_j e_j (1 − cos 2π f_c t)/2 is the chatter gate, and D the
damper. Nothing here keeps state: sample n at rate F is computed from t_n = n / F alone, so a block boundary, a longer
render or another split of the work never changes a sample's value.

What the validated-domain rule needs at every drive is recorded on the way: the knee slew's frontier of steps of x, and
the jumps of x″ and x‴ at every knot, with x and x′ there.
"""

from __future__ import annotations

import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy.optimize import brentq

from . import carrier, spectrum
from .curve import Curve, amplitude_curve, faded, mapped
from .patch import Noise, Patch, Storage, Tone
from .rattle import Grains, grains
from .storage import Stored, store

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

type Floats = NDArray[np.float64]
type Tables = dict[str, list[Floats]]  # each audible source's sub-band tables, by its path
type Pair = tuple[Floats, Floats]  # a quantity and its time derivative
type Band = tuple[Floats, Floats, Floats, Floats]  # a sub-band's e, e′, c and c′
type Span = tuple[int, int]  # internal samples a ≤ n < b
type Row = tuple[str, int, float, float]  # a knot's path, its time's index, Δx″ and Δx‴

TWO_PI = 2 * math.pi
CUBIC_TERMS = 4  # a cubic's coefficients: with more sub-bands than this, summing them first takes less work
END_ROUNDING_S = 1e-12  # how far apart two roundings of the sound's end may lie


def drive_alpha(db: float) -> float:
    """Return α with α / tanh α = 10^(db/20): the saturator's small-signal gain. 0 dB is bypass."""
    g = 10.0 ** (db / 20.0)
    if g == 1.0:  # 0 dB, or a drive too small to change a float's gain: bypass
        return 0.0
    # x / tanh x lies between x and x + 1, so [g − 1, g] brackets the root.
    root: float = brentq(
        lambda a: a / math.tanh(a) - g,
        g - 1.0,
        g,
        xtol=1e-300,
        rtol=4 * np.finfo(float).eps,
        maxiter=500,
    )
    return root


# The voice: the patch reduced to what synthesis needs; times in seconds.


@dataclass(frozen=True)
class SubBand:
    """One sub-band of a source, at one decay rate: its table's key, its envelope, and what it plays the shape at."""

    key: carrier.Key  # the table's cache key, without the rate
    env: Curve  # the source's shape on this sub-band's time map
    compression: float
    stretch: float
    rate: float  # how many times the shape's decibels its modes decay


@dataclass(frozen=True)
class Source:
    """A source as synthesis needs it: its lines' key, gain, shape, chatter, and sub-bands."""

    path: str  # "noise[1]", "tone[2]"
    kind: str  # "noise", "modes" or "tone"
    spec: NoiseSpec | ToneSpec  # what the lines are made of; the tables' common key
    gain: float  # g_j; 0 when silent
    shape: Curve  # e_j, which the chatter gate and the collisions follow
    chatter: float
    chatter_hz: float
    grains: Grains | None  # the take's collisions; None when the source does not rattle
    layout: spectrum.Layout
    subbands: tuple[SubBand, ...]  # every sub-band at the first decay rate, then at the next; empty when silent

    @property
    def start(self) -> float:
        """When the source starts: its shape's first knot."""
        return float(self.shape.t[0])

    @property
    def end(self) -> float:
        """When its last sub-band ends."""
        return max((float(sb.env.t[-1]) for sb in self.subbands), default=self.start)


@dataclass(frozen=True)
class Voice:
    """The patch reduced to what synthesis needs; times in seconds."""

    seed: int
    take: int
    sources: tuple[Source, ...]  # every source, in patch order, silent ones included so paths keep their numbers
    damper: Curve | None
    alpha: float
    t_src: float
    storage: Storage | None = None  # the patch's storage when it is on

    @property
    def audible(self) -> tuple[Source, ...]:
        """The sources that sound: those whose level is finite."""
        return tuple(s for s in self.sources if s.gain)


class Model(NamedTuple):
    """What the internal signal is read from: the voice, the interpolator to the rate it is read at, and the tables.

    With storage on, `stored` holds the sound as stored, which the playback reads instead of the sources.
    """

    voice: Voice
    ip: carrier.Interpolator
    tables: Tables
    stored: Stored | None = None


def _shape(knots: Sequence[tuple[float, float]]) -> Curve:
    """Make an amplitude curve from a patch's (ms, gain) knots, in seconds."""
    return amplitude_curve([ms / 1000 for ms, _ in knots], [g for _, g in knots])


@dataclass(frozen=True)
class NoiseSpec:
    """Everything a noise source's lines depend on: its cymbal, its strike, its spacing, its decays and its band."""

    kind: str  # "noise" or "modes"
    seed: int
    take: int
    spacing_hz: float
    spread: float
    band: tuple[float, float]


@dataclass(frozen=True)
class ToneSpec:
    """Everything a tone's lines depend on; struck tones are the same in every take, so takes share their tables."""

    seed: int  # 0 for a struck tone
    take: int  # 0 for a struck tone
    index: int  # the tone's number, which keys its free phases; 0 for a struck tone
    wave: str
    phase: str
    partials: tuple[tuple[float, float], ...]
    band: tuple[float, float]


def _spec(p: Patch, s: Noise | Tone, index: int) -> NoiseSpec | ToneSpec:
    """Return everything a source's lines depend on, and nothing else."""
    band = (float(s.band_hz[0]), float(s.band_hz[1]))
    if isinstance(s, Noise):
        return NoiseSpec(
            "noise" if s.spacing_hz == 0 else "modes",
            p.seed,
            p.take,
            float(s.spacing_hz),
            float(s.damping_spread),
            band,
        )
    free = s.phase == "free"
    return ToneSpec(
        p.seed if free else 0,
        p.take if free else 0,
        index if free else 0,
        s.wave,
        s.phase,
        tuple(s.partials),
        band,
    )


def voice(p: Patch) -> Voice:
    """Reduce the patch to what synthesis needs."""
    sources = []
    for path, s in p.sources:
        index = int(path[path.index("[") + 1 : -1])
        kind = "tone" if isinstance(s, Tone) else ("noise" if s.spacing_hz == 0 else "modes")
        spec = _spec(p, s, index)
        shape = _shape(s.amp)
        lay = spectrum.layout(s.f_ref, s.damping, s.bloom)
        gain = 0.0 if s.level_db == -math.inf else 10.0 ** (s.level_db / 20.0)
        subbands: tuple[SubBand, ...] = ()
        if gain:
            maps = list(zip(lay.compression(s.damping, s.damping_hz), lay.stretch(s.bloom), strict=True))
            subbands = tuple(
                SubBand(
                    (spec, (lay.f_ref, lay.step, lay.count), b),
                    mapped(faded(shape, rate), float(r), float(c)),
                    float(c),
                    float(r),
                    rate,
                )
                for b, (rate, (c, r)) in enumerate(itertools.product(_rates(spec), maps))
            )
        collisions = grains(shape, float(s.grains_hz), float(s.grain_ms), p.seed, p.take) if gain else None
        sources.append(
            Source(path, kind, spec, gain, shape, float(s.chatter), float(s.chatter_hz), collisions, lay, subbands),
        )
    damper = _shape(p.damper.amp) if p.damper.amp else None
    storage = p.storage if p.storage.bits else None
    return Voice(p.seed, p.take, tuple(sources), damper, drive_alpha(p.drive.db), p.length_ms / 1000, storage)


def lines(spec: NoiseSpec | ToneSpec) -> carrier.Lines:
    """Return a source's calibrated lines, coincident ones added: (bins, complex amplitudes)."""
    if isinstance(spec, NoiseSpec):
        found = spectrum.noise_lines(spec.seed, spec.take, spec.spacing_hz)
        return found.bins, spectrum.calibrated(found.bins, found.amps, spec.band, random=True)
    count = len(spec.partials)
    strike = spec.phase == "strike"
    phases = np.zeros(count) if strike else spectrum.free_phases(spec.seed, spec.take, spec.index, count)
    bins, amps, args = spectrum.tone_lines(spec.partials, spec.wave, phases)
    phasors = np.asarray(amps * np.exp(1j * args), dtype=np.complex128)
    return spectrum.merged(bins, spectrum.calibrated(bins, phasors, spec.band, random=False))


def _rates(spec: NoiseSpec | ToneSpec) -> list[float]:
    """Return the rates a source's lines decay at: only its modes differ."""
    return [float(r) for r in spectrum.decay_rates(spec.spread if isinstance(spec, NoiseSpec) else 0.0)]


def _split(spec: NoiseSpec | ToneSpec, lay: spectrum.Layout) -> list[spectrum.SubBand]:
    """Return the lines of every sub-band at every decay rate, in the order of a source's sub-bands."""
    bins, amps = lines(spec)
    if not isinstance(spec, NoiseSpec) or not spec.spread:
        return spectrum.split(bins, amps, lay)
    out = []
    for share in spectrum.decay_shares(spec.seed, spec.spacing_hz, spec.spread):
        keep = share > 0
        out += spectrum.split(bins[keep], amps[keep] * share[keep], lay)
    return out


def tables(v: Voice, rate: int) -> Tables:
    """Return each audible source's sub-band tables at the table rate, computed together and cached.

    A source's lines are drawn and split only when one of its tables is missing.
    """
    out = {}
    for s in v.audible:
        parts: list[spectrum.SubBand] = []

        def make(i: int, s: Source = s, parts: list[spectrum.SubBand] = parts) -> carrier.Lines:
            if not parts:
                parts.extend(_split(s.spec, s.layout))
            return parts[i].bins, parts[i].amps

        out[s.path] = carrier.tables([sb.key for sb in s.subbands], rate, make)
    return out


def sample_count(t_src: float, rate: int) -> int:
    """Count N = ⌊T_src·F⌋ + 1: every internal sample with n / F ≤ T_src, decided in float64."""
    n = math.floor(t_src * rate)
    while (n + 1) / rate <= t_src:
        n += 1
    while n / rate > t_src:
        n -= 1
    return n + 1


def sample_span(t0: float, t1: float, rate: int, count: int) -> tuple[int, int]:
    """Return the internal samples n with t0 ≤ n / rate ≤ t1, within [0, count)."""
    a = max(0, math.ceil(t0 * rate))
    while a > 0 and (a - 1) / rate >= t0:
        a -= 1
    while a / rate < t0:
        a += 1
    b = min(count, sample_count(t1, rate)) if t1 >= 0 else 0
    return a, max(a, b)


def gate(s: Source, n0: int, n1: int, rate: int) -> Floats:
    """Return G_j(n / rate) for n0 ≤ n < n1: the chatter gate 1 − d e_j (1 − cos 2π f_c t) / 2, times R if any."""
    t = np.arange(n0, n1) / rate
    out = np.ones_like(t)
    if s.chatter:
        out = 1.0 - s.chatter * s.shape.on(t) * 0.5 * (1.0 - np.cos(TWO_PI * s.chatter_hz * t))
    if s.grains is not None:
        out = out * s.grains.on_grid(n0, n1, rate)
    return out


def gates(s: Source, t: Floats) -> tuple[Pair, Pair]:
    """Return the chatter gate and R, each with its derivative, at ascending times: 1 and 0 where absent."""
    if s.chatter:
        kappa = 0.5 * (1.0 - np.cos(TWO_PI * s.chatter_hz * t))
        dkappa = 0.5 * TWO_PI * s.chatter_hz * np.sin(TWO_PI * s.chatter_hz * t)
        ej, dej = s.shape(t), s.shape.derivative(t)
        chatter = (1.0 - s.chatter * ej * kappa, -s.chatter * (dej * kappa + ej * dkappa))
    else:
        chatter = (np.ones_like(t), np.zeros_like(t))
    if s.grains is None:
        return chatter, (np.ones_like(t), np.zeros_like(t))
    return chatter, (s.grains.value(t), s.grains.derivative(t))


def synthesize_x(model: Model, rate: int, count: int, workers: int | None = None, *, damped: bool = True) -> Floats:
    """Return x[n] = x(n / rate) for 0 ≤ n < count; with `damped` off, the sources before the damper.

    Sources are added in patch order. Within a source, each fixed block sums its sub-bands in order, then takes the
    gate, the damper and the gain, so a sample never depends on how the blocks are shared among threads.
    """
    v, ip, tabs, _ = model
    x = np.zeros(count)
    damper = v.damper if damped else None
    workers = workers or carrier.threads()
    with carrier.single_threaded(), ThreadPoolExecutor(workers) as pool:
        for s in v.audible:
            lo, hi = sample_span(s.start, s.end, rate, count)
            if lo >= hi:
                continue
            spans = [sample_span(float(sb.env.t[0]), float(sb.env.t[-1]), rate, count) for sb in s.subbands]
            blocks = _Blocks(x, s, tabs[s.path], spans, (lo, hi), ip, rate, damper)
            list(pool.map(blocks.add, range(lo // carrier.BLOCK, (hi - 1) // carrier.BLOCK + 1)))
    return x


@dataclass(frozen=True)
class _Blocks:
    """One audible source, added to x block by block: each block's sub-bands summed in order, then gated and damped."""

    x: Floats  # the signal the blocks are added to, each block to its own samples
    source: Source
    tables: list[Floats]  # its sub-bands' tables
    spans: list[Span]  # where each sub-band sounds
    span: Span  # where the source sounds
    ip: carrier.Interpolator
    rate: int
    damper: Curve | None  # None: the sources before the damper

    def add(self, block: int) -> None:
        """Add one block of the source to x."""
        s, b0 = self.source, block * carrier.BLOCK
        n0, n1 = max(self.span[0], b0), min(self.span[1], b0 + carrier.BLOCK)
        t = np.arange(n0, n1) / self.rate
        acc = np.zeros(n1 - n0)
        # Decided on the whole block, not on what of it is rendered, so that a sample never depends on the length.
        start, end = b0 / self.rate, (b0 + carrier.BLOCK) / self.rate
        smooth = {i: terms for i, sb in enumerate(s.subbands) if (terms := sb.env.cubic(start, end)) is not None}
        if len(smooth) <= CUBIC_TERMS:
            smooth = {}
        if smooth:
            c = carrier.cubics([self.tables[i] for i in smooth], list(smooth.values()), self.ip, b0)
            acc += c[n0 - b0 : n1 - b0]
        for i, (sb, tab, (first, last)) in enumerate(zip(s.subbands, self.tables, self.spans, strict=True)):
            a, b = max(first, n0), min(last, n1)
            if a < b and i not in smooth:
                c = carrier.block(tab, self.ip, b0)
                acc[a - n0 : b - n0] += sb.env.on(t[a - n0 : b - n0]) * c[a - b0 : b - b0]
        factor = s.gain * gate(s, n0, n1, self.rate)
        if self.damper is not None:
            factor = factor * self.damper.on(t)
        self.x[n0:n1] += factor * acc


def saturate(alpha: float, x: Floats) -> Floats:
    """Return S_α(x) = tanh(αx) / tanh α, odd by construction; the identity when α = 0."""
    if not alpha:
        return x
    norm = np.tanh(np.array([alpha]))[0]  # the same tanh as below, so S(1) = 1 exactly
    out: Floats = np.copysign(np.tanh(alpha * np.abs(x)), x) / norm
    return out


def slope(alpha: ArrayLike, at: ArrayLike) -> Floats:
    """Return S′_α(x), the saturator's local gain: 1 undriven (α = 0). α broadcasts against x."""
    a, x = np.asarray(alpha, dtype=float), np.asarray(at, dtype=float)
    driven = a > 0
    out: Floats = np.where(driven, a * (1.0 - np.tanh(a * x) ** 2) / np.tanh(np.where(driven, a, 1.0)), 1.0)
    return out


def curvature(alpha: ArrayLike, at: ArrayLike) -> Floats:
    """Return S″_α(x) = −2α tanh(αx) S′_α(x): 0 undriven (α = 0). α broadcasts against x."""
    a, x = np.asarray(alpha, dtype=float), np.asarray(at, dtype=float)
    out: Floats = np.where(a > 0, -2.0 * a * np.tanh(a * x) * slope(a, x), 0.0)
    return out


# The knee slew at every drive.


@dataclass(frozen=True)
class Knees:
    """The knee slew at every drive, recorded in one pass (docs/design.md: The validated domain).

    Drive leaves the saturator's input x unchanged, so for any α

        q(α) = α · M(1/α),   M(m) = the largest step of x that crosses zero or has an end within |x| ≤ m.

    M is kept as its upper frontier: `crossing`, the largest step that crosses zero, which qualifies at every α, and the
    steps that beat it, each with its `reach`, the smaller |x| at its two ends. As α grows a step stops qualifying once
    α·reach > 1 and never qualifies again, so q grows at most in proportion to α and drops where α passes 1/reach.
    """

    crossing: float
    reach: Floats  # ascending
    step: Floats  # ascending: the largest step with at most that reach

    def largest(self, m: ArrayLike) -> Floats:
        """Return M(m) for m ≥ 0."""
        i = np.searchsorted(self.reach, np.asarray(m, dtype=float), side="right")
        best = self.step[np.maximum(i - 1, 0)] if self.step.size else np.zeros(np.shape(i))
        out: Floats = np.maximum(self.crossing, np.where(i > 0, best, 0.0))
        return out

    def at(self, alpha: ArrayLike) -> Floats:
        """Return q(α); 0 without drive."""
        a = np.asarray(alpha, dtype=float)
        driven = a > 0
        out: Floats = np.where(driven, a * self.largest(np.where(driven, 1.0 / np.where(driven, a, 1.0), 0.0)), 0.0)
        return out

    def drops(self) -> Floats:
        """Return the α at which q drops: the last α at which each frontier step still qualifies."""
        out: Floats = 1.0 / self.reach[self.reach > 0]
        return out


def _frontier(reach: Floats, step: Floats) -> tuple[Floats, Floats]:
    """Keep the points that no other beats with a smaller or equal reach and a larger or equal step."""
    if not reach.size:
        return reach, step
    order = np.lexsort((-step, reach))
    r, s = reach[order], step[order]
    keep = np.empty(s.size, dtype=bool)
    keep[0], keep[1:] = True, s[1:] > np.maximum.accumulate(s)[:-1]
    return r[keep], s[keep]


@dataclass(frozen=True)
class Slew:
    """Steps of the saturator's input x between consecutive internal samples."""

    peak: float  # the largest step anywhere
    knees: Knees = field(compare=False, repr=False)
    crest: int = field(default=0, compare=False)  # the internal sample with the largest |x|
    steep: int = field(default=0, compare=False)  # the end of the largest step that crosses zero

    def knee(self, alpha: float) -> float:
        """q_knee at α: the largest step of αx that crosses zero or touches |αx| ≤ 1."""
        return float(self.knees.at(alpha))


SLEW_BLOCK = 2**18


def slew_of(x: Floats) -> Slew:
    """Measure the knee frontier, the largest step, the crest and the steepest crossing of x, from silence before it."""
    prev, peak = 0.0, 0.0
    crossing, crest, crest_x, steep = 0.0, 0, 0.0, 0
    reach: list[Floats] = []
    steps: list[Floats] = []
    for n0 in range(0, x.size, SLEW_BLOCK):
        xb = x[n0 : n0 + SLEW_BLOCK]
        u = np.concatenate(([prev], xb))
        step = np.abs(np.diff(u))
        a, b = u[:-1], u[1:]
        peak = max(peak, float(step.max()))
        crosses = np.signbit(a) != np.signbit(b)
        c = float(np.max(step, where=crosses, initial=0.0))
        if c > crossing:
            crossing, steep = c, n0 + int(np.argmax(np.where(crosses, step, -1.0)))
        beats = ~crosses & (step > crossing)
        if beats.any():
            r, s = _frontier(np.minimum(np.abs(a), np.abs(b))[beats], step[beats])
            reach.append(r)
            steps.append(s)
        i = int(np.argmax(np.abs(xb)))
        if abs(xb[i]) > crest_x:
            crest, crest_x = n0 + i, abs(float(xb[i]))
        prev = xb[-1]
    r = np.concatenate(reach) if reach else np.zeros(0)
    s = np.concatenate(steps) if steps else np.zeros(0)
    keep = s > crossing
    r, s = _frontier(r[keep], s[keep])
    return Slew(peak, Knees(crossing, r, s), crest, steep)


def stored_sound(v: Voice, rate: int, count: int, ip: carrier.Interpolator, tabs: Tables) -> Stored | None:
    """Return the sound as stored from the internal samples 0 ≤ n < count, or None without storage."""
    if v.storage is None:
        return None
    return store(synthesize_x(Model(v, ip, tabs), rate, count, damped=False), rate, v.storage)


def internal(
    v: Voice,
    rate: int,
    count: int,
    ip: carrier.Interpolator,
    tabs: Tables,
) -> tuple[Floats, Floats, Slew, Stored | None]:
    """Return (x, y, slew, stored): the saturator's input and output at the internal samples 0 ≤ n < count.

    With storage on, the sources are stored, played back and damped; `stored` is the sound as stored.
    """
    stored = stored_sound(v, rate, count, ip, tabs)
    if stored is None:
        x = synthesize_x(Model(v, ip, tabs), rate, count)
        return x, saturate(v.alpha, x), slew_of(x), None
    x = stored.play(rate, 0, count)
    if v.damper is not None:
        x = x * v.damper.on(np.arange(count) / rate)
    return x, saturate(v.alpha, x), slew_of(x), stored


# The kink bound.

ZETA3, ZETA4 = 1.2020569031595942, math.pi**4 / 90
INTERPOLATION_MARGIN = 1.01  # covers the carriers' evaluation at knots (docs/design.md: The validated domain)


@dataclass(frozen=True)
class Part:
    """One source's parts of x and x′ at some times."""

    gate: Pair  # (G, G′)
    sum: Pair  # (W, W′): its sub-bands' envelopes times their carriers, summed
    bands: list[Band]  # each sub-band's (e, e′, c, c′)
    chatter: Pair  # the chatter gate and its derivative: G is it times R
    rattle: Pair  # (R, R′)


@dataclass(frozen=True)
class State:
    """Everything x and x′ are made of, at some times."""

    x: Floats
    dx: Floats
    damper: Pair  # (D, D′)
    sources: dict[str, Part]  # by the source's path


def state(v: Voice, times: ArrayLike, ip: carrier.Interpolator, tabs: Tables) -> State:
    """Return x, x′ and their parts at arbitrary times, with the carriers from the interpolator's continuous kernel."""
    t = np.atleast_1d(np.asarray(times, dtype=float))
    if v.damper is not None:
        d, dd = v.damper(t), v.damper.derivative(t)
    else:
        d, dd = np.ones_like(t), np.zeros_like(t)
    weights = carrier.weights(ip, t)
    x, dx = np.zeros_like(t), np.zeros_like(t)
    parts = {}
    for s in v.audible:
        w, dw = np.zeros_like(t), np.zeros_like(t)
        bands: list[Band] = []
        for sb, tab in zip(s.subbands, tabs[s.path], strict=True):
            c, dc = carrier.at_weights(tab, weights)
            e, de = sb.env(t), sb.env.derivative(t)
            w += e * c
            dw += de * c + e * dc
            bands.append((e, de, c, dc))
        (c_g, dc_g), (r, dr) = gates(s, t)
        g, dg = c_g * r, dc_g * r + c_g * dr
        x += s.gain * d * g * w
        dx += s.gain * ((dd * g + d * dg) * w + d * g * dw)
        parts[s.path] = Part((g, dg), (w, dw), bands, (c_g, dc_g), (r, dr))
    return State(x, dx, (d, dd), parts)


@dataclass(frozen=True)
class Kinks:
    """The jumps of x″ and x‴ at every knot, with x and x′ there: all the kink bound needs but α.

    Each row is one term's jump at one knot, named by the knot's path. Jumps at the same instant are bounded separately,
    which the triangle inequality allows. Drive acts only through the saturator, so these are computed once per render
    and the bound follows at any drive.
    """

    paths: tuple[str, ...]  # the knot's path, such as "noise[2].amp[3]", per row
    t: Floats
    x: Floats
    dx: Floats
    d2: Floats  # Δx″
    d3: Floats  # Δx‴


def _no_kinks() -> Kinks:
    """Return the kinks of a render with none."""
    empty = np.zeros(0)
    return Kinks((), empty, empty, empty, empty, empty)


def kink_terms(v: Voice, ip: carrier.Interpolator, tabs: Tables, stored: Stored | None = None) -> Kinks:
    """Return every term's jumps at every knot (docs/design.md): sub-band shapes, the gates and the damper.

    A stored sound is played back smoothly: what kinks its sources had is in what was stored, and only the damper that
    multiplies the playback adds any.
    """
    if stored is not None:
        return _stored_kinks(v, stored)
    times = [sb.env.t for s in v.audible for sb in s.subbands]
    times += [s.shape.t for s in v.audible if s.chatter]
    times += [s.grains.knots()[0] for s in v.audible if s.grains is not None]
    if v.damper is not None:
        times.append(v.damper.t)
    if not v.audible:  # silence has no kinks, whatever its damper does
        return _no_kinks()
    grid = np.unique(np.concatenate(times))
    # Nothing after the sound's end is rendered. The end is computed in ms from the patch and a sub-band's last knot in
    # s from its time map, which may round an ulp apart: a knot that close to the end still counts.
    grid = grid[grid <= v.t_src + END_ROUNDING_S]
    st = state(v, grid, ip, tabs)
    where = {float(u): i for i, u in enumerate(grid)}
    rows: list[Row] = []
    for s in v.audible:
        rows += _source_kinks(s, st, where, grid)
    if v.damper is not None:
        rows += _damper_kinks(v, v.damper, st, where)
    if not rows:
        return _no_kinks()
    i = np.array([row[1] for row in rows])
    return Kinks(
        tuple(row[0] for row in rows),
        grid[i],
        st.x[i],
        st.dx[i],
        np.array([row[2] for row in rows], dtype=float),
        np.array([row[3] for row in rows], dtype=float),
    )


def _stored_kinks(v: Voice, stored: Stored) -> Kinks:
    """Return the damper's jumps on a stored sound's playback, the only kinks it has."""
    if v.damper is None:
        return _no_kinks()
    knots = v.damper.t[v.damper.t <= v.t_src + END_ROUNDING_S]
    played, slope = stored.at(knots)
    d, dd = v.damper(knots), v.damper.derivative(knots)
    j2, j3 = (j[: knots.size] for j in v.damper.jumps())
    paths = tuple(f"damper.amp[{k}]" for k in range(1, knots.size + 1))
    return Kinks(paths, knots, played * d, slope * d + played * dd, j2 * played, j3 * played + 3 * j2 * slope)


def _rows(where: dict[float, int], paths: list[str], knots: Floats, j2: Floats, j3: Floats) -> list[Row]:
    """Return the rows of the knots that lie on the grid and jump at all."""
    rows = []
    for path, tk, a, b in zip(paths, knots, j2, j3, strict=True):
        i = where.get(float(tk))
        if i is not None and (a or b):
            rows.append((path, i, float(a), float(b)))
    return rows


def _index(where: dict[float, int], knots: Floats) -> NDArray[np.intp]:
    """Return each knot's index on the grid, or 0 for one past the sound's end, which `_rows` leaves out."""
    return np.array([where.get(float(u), 0) for u in knots], dtype=np.intp)


def _source_kinks(s: Source, st: State, where: dict[float, int], grid: Floats) -> list[Row]:
    """Return one source's rows: its sub-band envelopes' jumps, then its chatter gate's, then its collisions'."""
    d, dd = st.damper
    part = st.sources[s.path]
    g, dg = part.gate
    names = [f"{s.path}.amp[{k}]" for k in range(1, s.shape.t.size + 1)]
    rows = []
    for sb, (_, _, c, dc) in zip(s.subbands, part.bands, strict=True):
        idx = _index(where, sb.env.t)
        j2, j3 = sb.env.jumps()
        f, df = s.gain * d[idx] * g[idx], s.gain * (dd[idx] * g[idx] + d[idx] * dg[idx])
        cc, dcc = c[idx], dc[idx]
        rows += _rows(where, names, sb.env.t, f * cc * j2, f * cc * j3 + 3 * j2 * (df * cc + f * dcc))
    if s.chatter:
        idx = _index(where, s.shape.t)
        tk = grid[idx]
        kappa = 0.5 * (1.0 - np.cos(TWO_PI * s.chatter_hz * tk))
        dkappa = 0.5 * TWO_PI * s.chatter_hz * np.sin(TWO_PI * s.chatter_hz * tk)
        e2, e3 = s.shape.jumps()
        c2, c3 = -s.chatter * kappa * e2, -s.chatter * (kappa * e3 + 3 * dkappa * e2)
        r, dr = part.rattle[0][idx], part.rattle[1][idx]
        g2, g3 = r * c2, r * c3 + 3 * dr * c2  # the whole gate's jumps: the chatter gate's, times R
        f, df = _riding(s, st, idx)
        rows += _rows(where, names, s.shape.t, f * g2, f * g3 + 3 * g2 * df)
    if s.grains is not None:
        knots, r2, r3 = s.grains.knots()
        idx = _index(where, knots)
        cg, dcg = part.chatter[0][idx], part.chatter[1][idx]
        g2, g3 = cg * r2, cg * r3 + 3 * dcg * r2  # the whole gate's jumps: R's, times the chatter gate
        f, df = _riding(s, st, idx)
        rows += _rows(where, [f"{s.path}.grains"] * knots.size, knots, f * g2, f * g3 + 3 * g2 * df)
    return rows


def _riding(s: Source, st: State, idx: NDArray[np.intp]) -> Pair:
    """Return what a jump in a source's gate multiplies at the knots idx, g D W, and its derivative."""
    d, dd = st.damper
    w, dw = st.sources[s.path].sum
    return s.gain * d[idx] * w[idx], s.gain * (dd[idx] * w[idx] + d[idx] * dw[idx])


def _damper_kinks(v: Voice, damper: Curve, st: State, where: dict[float, int]) -> list[Row]:
    """Return the damper's rows: each knot of it is a kink of every source it multiplies."""
    idx = _index(where, damper.t)
    whole, dwhole = np.zeros(st.x.size), np.zeros(st.x.size)
    for s in v.audible:
        (g, dg), (w, dw) = st.sources[s.path].gate, st.sources[s.path].sum
        whole += s.gain * g * w
        dwhole += s.gain * (dg * w + g * dw)
    j2, j3 = damper.jumps()
    names = [f"damper.amp[{k}]" for k in range(1, damper.t.size + 1)]
    return _rows(where, names, damper.t, j2 * whole[idx], j3 * whole[idx] + 3 * j2 * dwhole[idx])


def kink_weights(rate: int, band: float) -> tuple[float, float]:
    """Return the kink bound's weights of a jump in x″ and in x‴ at rate F, for the band the decimator passes."""
    return (
        INTERPOLATION_MARGIN * 4 * ZETA3 * band / (TWO_PI * rate) ** 3,
        INTERPOLATION_MARGIN * 4 * ZETA4 * band / (TWO_PI * rate) ** 4,
    )


def kink_contributions(k: Kinks, alpha: ArrayLike, rate: int, band: float) -> Floats:
    """Return each row's share of the kink bound at one drive, or at many: α broadcasts against the rows.

    A jump J in the n-th derivative of y gives a spectrum falling as J / (2πf)^(n+1); sampling at F folds its parts near
    every multiple of F into the band the decimator passes, below `band`, so the error is at most 4
    ζ(n+1) · band · |J| / (2πF)^(n+1). Through the saturator y″ jumps by S′·Δx″ and y‴ by S′·Δx‴ + 3·S″·x′·Δx″.
    """
    w2, w3 = kink_weights(rate, band)
    g1, g2 = slope(alpha, k.x), curvature(alpha, k.x)
    out: Floats = w2 * np.abs(g1 * k.d2) + w3 * np.abs(g1 * k.d3 + 3 * g2 * k.dx * k.d2)
    return out


def kink_bound(k: Kinks, alpha: float, rate: int, band: float) -> float:
    """Bound the output error from the curves' kinks, at unity gain."""
    return float(np.sum(kink_contributions(k, alpha, rate, band)))


def kink_bounds(k: Kinks, alphas: ArrayLike, rate: int, band: float) -> Floats:
    """Return the kink bound at many drives at once."""
    out: Floats = np.sum(kink_contributions(k, np.asarray(alphas, dtype=float)[:, None], rate, band), axis=1)
    return out


def kink_knots(k: Kinks, alpha: float, rate: int, band: float) -> list[tuple[str, float]]:
    """Return each knot's share of the kink bound, summed over its terms: (path, contribution), largest first."""
    shares: dict[str, float] = {}
    for path, c in zip(k.paths, kink_contributions(k, alpha, rate, band), strict=True):
        shares[path] = shares.get(path, 0.0) + float(c)
    return sorted(shares.items(), key=lambda row: -row[1])
