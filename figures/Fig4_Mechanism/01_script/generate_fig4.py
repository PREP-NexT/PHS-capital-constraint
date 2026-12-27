#!/usr/bin/env python3
"""Fig. 4 (Mechanism, since 2026-11-25): a = solar PV and wind seasonal profile (normalized capacity factor,
UNCONSTRAINED capacity weights); b = storage fleet charging and discharge profile (normalized), UNCONSTRAINED and
CONSTRAINED; c = daily generation and storage by season (dry, monsoon) for both scenarios.
Drawing code and data builders live in ../../Fig3_Impact/01_script (variant_fig3_split.build_mechanism3), which
reads Fig3_Impact/00_data/processed; the three CSVs used are hard-linked in ../00_data/raw for reference.
Writes ../02_runs/<ts>/fig4.{pdf,png}, fig4_data.xlsx, fig4_caption.md, provenance/; syncs ../03_uptodate/.
Usage: python generate_fig4.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
LIB = FIG.parent / "Fig3_Impact" / "01_script"
sys.path.insert(0, str(LIB))
import generate_fig3 as g3            # noqa: E402
import generate_fig3_impact as gi     # noqa: E402
import variant_fig3_split as vs       # noqa: E402


def main() -> None:
    out = FIG / "02_runs" / g3.OUT.name
    out.mkdir(parents=True)
    fig, sheets = vs.build_mechanism4()
    gi.publish(out, "fig4", fig, sheets, FIG, [Path(__file__), LIB / "variant_fig3_split.py",
                                                LIB / "variant_fig3_annual.py", LIB / "generate_fig3.py"])


if __name__ == "__main__":
    main()
