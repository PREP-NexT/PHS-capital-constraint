#!/usr/bin/env python3
"""Fig. 3 (Impact, since 2026-11-25): a = cost change due to the public capital constraint; b = change in 2050
generation by technology (waterfall, TWh/year). Drawing code: variant_fig3_split.build_impact2.
Writes ../02_runs/<ts>/fig3.{pdf,png}, fig3_data.xlsx, fig3_caption.md, provenance/; syncs ../03_uptodate/.
The former combined Fig. 3 (generate_fig3.py main) is kept as a helper library and is no longer the main figure.
Usage: python generate_fig3_impact.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate_fig3 as g3          # noqa: E402
import variant_fig3_split as vs     # noqa: E402

FIG = HERE.parent


def publish(out: Path, stem: str, fig, sheets: dict, fig_dir: Path, scripts: list[Path]) -> None:
    g3.OUT = out
    g3.save_pub(fig, stem)
    with pd.ExcelWriter(out / f"{stem}_data.xlsx") as xw:
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name[:31], index=False)
    cap = fig_dir / f"{stem}_caption.md"
    if cap.exists():
        shutil.copy2(cap, out / cap.name)
    prov = out / "provenance"; prov.mkdir()
    for f in scripts:
        shutil.copy2(f, prov / f.name)
    dst = fig_dir / "03_uptodate"
    dst.mkdir(exist_ok=True)
    for f in dst.iterdir():
        if f.is_file() and f.name != "UPTODATE.md":
            f.unlink()
    files = sorted(p for p in out.iterdir() if p.is_file())
    for f in files:
        shutil.copy2(f, dst / f.name)
    (dst / "UPTODATE.md").write_text(f"# Up-to-date {stem} outputs\n\n- Run: `02_runs/{out.name}`\n- Files: "
                                     + ", ".join(f"`{f.name}`" for f in files) + "\n")
    print(f"wrote {out}; 03_uptodate synced")


def main() -> None:
    out = FIG / "02_runs" / g3.OUT.name
    out.mkdir(parents=True)
    fig, sheets = vs.build_impact3()
    publish(out, "fig3", fig, sheets, FIG, [Path(__file__), HERE / "variant_fig3_split.py",
                                            HERE / "variant_fig3_annual.py", HERE / "generate_fig3.py"])


if __name__ == "__main__":
    main()
