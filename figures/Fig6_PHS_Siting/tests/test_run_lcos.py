"""Tests for the LCOS helpers of run_lcos.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_script"))
from run_lcos import fleet_cycles, crf  # noqa: E402


def test_fleet_cycles_are_discharge_per_unit_of_energy_capacity():
    # 18-hour CL: 1,000 MW -> 18,000 MWh, 1.8 TWh/yr; 200-hour OL: 500 MW -> 100,000 MWh, 0.2 TWh/yr
    gen = pd.Series({"18-hour CL THA": 1.8e6, "200-hour OL THA": 0.2e6, "4-hour Battery": 9e9})
    ins = pd.Series({"18-hour CL THA": 1000.0, "200-hour OL THA": 500.0, "4-hour Battery": 1e4})
    assert fleet_cycles(gen, ins) == pytest.approx(2.0e6 / 118_000.0)


def test_fleet_cycles_without_phs_are_zero():
    assert fleet_cycles(pd.Series({"4-hour Battery": 1.0}), pd.Series({"4-hour Battery": 1.0})) == 0.0


def test_capital_recovery_factor():
    assert crf(40, 0.07) == pytest.approx(0.0750088, rel=1e-5)
