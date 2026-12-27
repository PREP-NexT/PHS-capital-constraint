"""Tests of the v3 input layer (real rates, zero WACC, PHS cost inputs) and of the existing-plant rule (Bac Ai)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_script"))
import v3_inputs as v3  # noqa: E402
from existing_phs import load_plants  # noqa: E402


def test_crf_at_zero_rate_is_one_over_lifetime():
    assert v3.crf(70, 0.0) == pytest.approx(1 / 70)
    assert v3.crf(40, 0.07) == pytest.approx(0.0750088, rel=1e-5)


def test_discount_rate_is_real_4_56_percent():
    assert v3.discount_rate() == pytest.approx(0.0456379, rel=1e-5)


@pytest.mark.parametrize("scen,expect", [
    ("CONSTRAINED", dict(Thailand=2.34, Vietnam=3.51, Myanmar=0.0, Cambodia=0.0, Laos=0.0)),
    ("UNCONSTRAINED", dict(Thailand=2.34, Vietnam=3.51, Myanmar=0.0, Cambodia=0.0, Laos=0.0)),
    ("MITIGATION", dict(Thailand=2.90, Vietnam=3.64, Myanmar=3.46, Cambodia=2.90, Laos=3.22)),
])
def test_phs_wacc_matches_input_readme(scen, expect):
    for zone, w in expect.items():
        assert 100 * v3.phs_wacc(scen, zone, "50-hour CL VNM AAA") == pytest.approx(w, abs=0.006)


def test_phs_cost_inputs_v3():
    assert v3.tech_rate("CONSTRAINED", "tech_fixed_OM_cost", "18-hour CL THA AA", 2040) == pytest.approx(21000)
    assert v3.tech_rate("CONSTRAINED", "tech_variable_OM_cost", "18-hour CL THA AA", 2040) == 0
    rte = (v3.tech_rate("MITIGATION", "storage_charge_efficiency", "50-hour CL VNM AAA", 2050)
           * v3.tech_rate("MITIGATION", "storage_discharge_efficiency", "50-hour CL VNM AAA", 2050))
    assert rte == pytest.approx(0.8008)
    assert v3.lifetime("50-hour CL VNM AAA") == 70
    assert v3.line_cost_per_mw_km() == pytest.approx(505.035)


def test_bac_ai_is_an_existing_model_plant_from_2030():
    p = load_plants().set_index("name")
    assert p.loc["Bac Ai", "in_model"] and p.loc["Bac Ai", "existing_from"] <= 2030
    assert p.loc["Bac Ai", "energy_GWh"] == pytest.approx(7.2)            # model holds 6 h (design 7 h)
    assert p["in_model"].all() and p["power_MW"].sum() == pytest.approx(2731)
