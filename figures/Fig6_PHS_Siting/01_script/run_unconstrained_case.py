#!/usr/bin/env python3
"""Siting and plant LCOS of the UNCONSTRAINED scenario, for Supplementary Fig. 15 (2026-12-03).

Same rules and code as run_siting.py and run_lcos.py, run as a separate case so that the CONSTRAINED and MITIGATION
results (Fig. 6, Supplementary Fig. 14) are not changed. Writes ../00_data/processed/cases/UNCONSTRAINED/.
Usage (from 01_script/): python3 run_unconstrained_case.py
"""
from __future__ import annotations

import sys

import run_lcos
import run_siting

CASE = "UNCONSTRAINED"


def main() -> None:
    scenarios = {CASE: "MSEA_UNCONSTRAINED_v3.nc"}                     # v3 run of 2026-12-23
    run_siting.SCEN = run_lcos.SCEN = scenarios
    sys.argv = [sys.argv[0], "--tag", CASE]
    run_siting.main()
    run_lcos.main()


if __name__ == "__main__":
    main()
