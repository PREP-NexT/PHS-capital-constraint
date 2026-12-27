"""Tests of the rule that closed-loop designs on the same two reservoirs are one site (site_identity.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_script"))

from site_identity import canonical_ids


def frame(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["scenario", "id", "res_a", "res_b"])


def test_designs_on_the_same_two_reservoirs_take_the_constrained_id():
    sel = frame([("MITIGATION", "CL2", "R2", "R1"), ("CONSTRAINED", "CL1", "R1", "R2")])

    ids = canonical_ids(sel)

    assert ids == {"CL1": "CL1", "CL2": "CL1"}


def test_designs_sharing_only_one_reservoir_stay_separate():
    sel = frame([("CONSTRAINED", "CL1", "R1", "R2"), ("MITIGATION", "CL3", "R1", "R3")])

    assert canonical_ids(sel) == {"CL1": "CL1", "CL3": "CL3"}


def test_sites_without_reservoir_ids_are_never_merged():
    sel = frame([("CONSTRAINED", "OL1", np.nan, np.nan), ("MITIGATION", "OL2", np.nan, np.nan)])

    assert canonical_ids(sel) == {"OL1": "OL1", "OL2": "OL2"}
