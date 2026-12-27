#!/usr/bin/env python3
"""Supplementary Fig. 7 (country breakdown of Fig. 3a): change in 2050 generation by technology in each country,
CONSTRAINED minus UNCONSTRAINED (moderate battery costs), one Fig. 3a style waterfall per country.

Input : v3 runs MSEA_{CONSTRAINED,UNCONSTRAINED}_v3.nc (2026-12-23; opened with data_v3_20261223/v3_results.py,
        hard links in ../00_data/raw/results).
Storage rows are discharge; the total is the sum of the technology rows (net imports are a separate row below the total); the percentage
is relative to the country's UNCONSTRAINED generation including storage discharge, as in Fig. 3a.
Output: ../02_runs/<ts>/figSI_country_generation.{pdf,png}, _data.xlsx, provenance/; 03_uptodate mirrors it.
Usage : python3 generate_figSI_country_generation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "FigSI_lib"))
import si_common as c  # noqa: E402
import si_panels as p  # noqa: E402
import pandas as pd  # noqa: E402

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw"
RUNS = {"CONSTRAINED": "MSEA_CONSTRAINED_v3.nc", "UNCONSTRAINED": "MSEA_UNCONSTRAINED_v3.nc"}


def main() -> None:
    run = c.Run(__file__, "figSI_country_generation")
    ds = {s: c.open_v3(s) for s in RUNS}
    gen = {s: c.generation(d) for s, d in ds.items()}
    delta = (gen["CONSTRAINED"] - gen["UNCONSTRAINED"]).reindex(index=c.COUNTRIES, columns=c.TECHS)
    imports = (c.net_import(ds["CONSTRAINED"]) - c.net_import(ds["UNCONSTRAINED"])).reindex(c.COUNTRIES)
    base = gen["UNCONSTRAINED"].sum(axis=1).reindex(c.COUNTRIES)
    assert abs(delta.values.sum() + 28.6) < 1.5, delta.values.sum()       # v3: MSEA total as Fig. 3a
    fig = p.country_waterfalls({k: delta.loc[k].to_dict() for k in c.COUNTRIES}, base.to_dict(), 0,
                               "Change in generation in 2050 [TWh/year]",
                              extra=imports.to_dict())
    run.save(fig)
    table = delta.assign(Total=delta.sum(axis=1), net_import_change=imports, UNCONSTRAINED_total=base)
    run.finish({"generation_change_TWh": table.reset_index(names="country").round(3)},
               [RAW / "results" / f for f in RUNS.values()] + [p.LIB_SCRIPT, p.FIG3_SCRIPT])
    print(table.round(1).to_string())


if __name__ == "__main__":
    main()
