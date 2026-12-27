"""Which selected designs are the same physical site (used to draw Fig. 6a)."""
from __future__ import annotations

import pandas as pd


def canonical_ids(sel: pd.DataFrame) -> dict[str, str]:
    """Map every selected design id to one id per site.

    Closed-loop designs on the same two reservoirs (columns `res_a`, `res_b`, in either order) are one site that the
    scenarios build at different sizes; it takes the id of the CONSTRAINED design. Designs without reservoir ids
    (open loop) keep their own id.
    """
    ordered = sel.sort_values("scenario", key=lambda s: s != "CONSTRAINED", kind="stable")
    first: dict[tuple[str, str], str] = {}
    out: dict[str, str] = {}
    for r in ordered.itertuples():
        if pd.isna(r.res_a) or pd.isna(r.res_b):
            out[r.id] = r.id
            continue
        pair = tuple(sorted((str(r.res_a), str(r.res_b))))
        out[r.id] = first.setdefault(pair, r.id)
    return out
