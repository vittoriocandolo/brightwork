# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: GPL-3.0-or-later

"""Write the golden renders that tests/test_golden.py compares against (docs/design.md: Reproducibility).

Each is the render of a frozen patch in tests/golden, chosen to cover every stage: modes and continuous noise, square
tones with free phases, damping and bloom over many sub-bands, chatter, a choke, drive, struck sine partials, the 44.1
and 96 kHz exports, a stereo pair, rattles: jingles under chatter and a head sharing their collisions, storage: an open
hat stored in 6 bits at 24 kHz, choked and driven, at 96 kHz, and decay spread: a splash whose modes decay at nine
rates. They are not the presets, whose voicing may still change. Only regenerate them for a deliberate change to the
sound, and say so in the commit.

    uv run python -m tools.golden
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from brightwork_synth.patch import loads
from brightwork_synth.render import export, render_takes

if TYPE_CHECKING:
    from collections.abc import Sequence

GOLDEN = Path(__file__).resolve().parent.parent / "tests" / "golden"
SETS = {  # name: (files, stereo)
    "hat": (2, False),
    "analog": (2, False),
    "crash": (1, True),
    "choked": (2, False),
    "bell": (1, False),
    "rattle": (2, False),
    "stored": (2, False),
    "spread": (1, False),
}


def main(argv: Sequence[str] | None = None) -> int:
    """Render every golden set again, and write its files over the recorded ones."""
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    for name, (files, stereo) in SETS.items():
        p = loads((GOLDEN / f"{name}.toml").read_text(encoding="utf-8"))
        audio, report = render_takes(p, files, stereo=stereo)
        for a, f in zip(audio, report.files, strict=True):
            export(GOLDEN / f"{name}_{f.number}.wav", a, p, report, f)
        sys.stdout.write(f"{name}: {len(audio)} file(s) of {audio[0].shape} at {p.output.sample_rate} Hz\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
