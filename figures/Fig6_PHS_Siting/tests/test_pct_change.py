"""Tests of the change relative to CONSTRAINED shown under the MITIGATION values of Fig. 6b."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_script"))

from generate_fig6 import pct_label


@pytest.mark.parametrize("value, base, expected", [
    (21.0, 20.0, "(+5.0%)"),
    (19.0, 20.0, "(−5.0%)"),                      # typographic minus
    (20.0, 20.0, "(+0.0%)"),
])
def test_pct_label_gives_signed_change_with_one_decimal(value, base, expected):
    assert pct_label(value, base) == expected
