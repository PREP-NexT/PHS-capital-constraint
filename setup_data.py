#!/usr/bin/env python3
"""Unpack compressed datasets and restore hardlinked scenario/figure inputs.

GitHub limits individual file sizes (<100 MB) and discourages storing dozens of
duplicated copies of identical large CSV files. This repository therefore stores:

  1. Base model inputs (inputs/input_v3_20261223/input/) with the four largest
     CSVs gzip-compressed (.csv.gz).
  2. Each of the 45 scenarios in inputs/input_v3_20261223/scenarios/<name>/
     with ONLY the CSV files that differ from the base input (weather-year
     profiles gzip-compressed as .csv.gz) plus _absent_files.txt when a base
     file is intentionally omitted (e.g. finance_public_debt_max_zone.csv in
     UNCONSTRAINED, PPP_RDF, and MITIGATION).
  3. Large spatial footprint cache in figures/Fig6_PHS_Siting/ compressed as
     footprints.gpkg.gz, and a manifest (figures/_model_inputs_links.json)
     mapping the 11 base CSV copies used by figure preparation scripts.

Run this script once after cloning:

    python setup_data.py

It decompresses all .gz archives, populates all 45 scenario input folders and
figure model_inputs folders via hardlinks (falling back to copies if needed),
and verifies inputs/input_v3_20261223/SHA256SUMS.txt.

Additional modes:
    python setup_data.py --check   # verify integrity without modifying files
    python setup_data.py --clean   # remove unpacked/linked files
    python setup_data.py --copy    # copy instead of hardlinking
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT_ROOT = ROOT / "inputs" / "input_v3_20261223"
BASE_INPUT = INPUT_ROOT / "input"
SCENARIOS_DIR = INPUT_ROOT / "scenarios"
SHA_FILE = INPUT_ROOT / "SHA256SUMS.txt"
FIG_LINKS_FILE = ROOT / "figures" / "_model_inputs_links.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path, force_copy: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if not force_copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def find_gz_files() -> list[Path]:
    targets: list[Path] = []
    for base in (INPUT_ROOT, ROOT / "figures"):
        if base.exists():
            targets.extend(sorted(base.rglob("*.gz")))
    return targets


def load_absent_files(scen_dir: Path) -> set[str]:
    f = scen_dir / "_absent_files.txt"
    if not f.exists():
        return set()
    return {
        line.strip()
        for line in f.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def load_figure_links() -> list[dict[str, str]]:
    if not FIG_LINKS_FILE.exists():
        return []
    return json.loads(FIG_LINKS_FILE.read_text(encoding="utf-8"))


def do_unpack(force: bool = False, force_copy: bool = False) -> int:
    t0 = time.time()

    # 1. Decompress all .gz files
    gz_files = find_gz_files()
    decompressed = 0
    for gz in gz_files:
        out = gz.with_suffix("")  # strips trailing .gz
        if out.exists() and not force:
            continue
        with gzip.open(gz, "rb") as src, out.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        decompressed += 1
    print(f"[1/4] Decompressed {decompressed} / {len(gz_files)} .gz archives.")

    # 2. Populate unchanged base CSVs into every scenario input/ directory
    base_csvs = sorted(p for p in BASE_INPUT.glob("*.csv") if p.is_file())
    linked_scen = 0
    scen_dirs = sorted(p for p in SCENARIOS_DIR.iterdir() if p.is_dir())
    for sdir in scen_dirs:
        absent = load_absent_files(sdir)
        sinp = sdir / "input"
        sinp.mkdir(parents=True, exist_ok=True)
        # Do not overwrite scenario-specific overrides (tracked .csv or .csv.gz)
        overrides = {p.name for p in sinp.glob("*.csv.gz")}
        override_csvs = {n[:-3] for n in overrides}
        for bcsv in base_csvs:
            name = bcsv.name
            if name in absent or name in override_csvs:
                continue
            dst = sinp / name
            if dst.exists() and not force:
                continue
            # If a tracked override CSV already exists (not a link to base), keep it
            if dst.exists() and dst.stat().st_ino != bcsv.stat().st_ino and not force:
                continue
            if not dst.exists():
                link_or_copy(bcsv, dst, force_copy=force_copy)
                linked_scen += 1
    print(
        f"[2/4] Populated {linked_scen} unchanged base CSV links across "
        f"{len(scen_dirs)} scenario directories."
    )

    # 3. Populate figure model_inputs links
    fig_links = load_figure_links()
    linked_fig = 0
    for item in fig_links:
        src = ROOT / item["src"]
        dst = ROOT / item["dst"]
        if not src.exists():
            print(f"ERROR: Missing base source for figure link: {src}", file=sys.stderr)
            return 1
        if dst.exists() and not force:
            continue
        link_or_copy(src, dst, force_copy=force_copy)
        linked_fig += 1
    print(f"[3/4] Restored {linked_fig} / {len(fig_links)} figure model_inputs files.")

    # 4. Verify SHA256SUMS.txt
    rc = verify_all()
    elapsed = time.time() - t0
    if rc == 0:
        print(f"[4/4] All checksums and data checks passed in {elapsed:.1f}s.")
    return rc


def verify_all() -> int:
    errors = 0

    # Check .gz unpacked targets exist
    for gz in find_gz_files():
        out = gz.with_suffix("")
        if not out.exists():
            print(f"MISSING unpacked file: {out.relative_to(ROOT)}", file=sys.stderr)
            errors += 1

    # Check SHA256SUMS.txt
    if SHA_FILE.exists():
        checked = 0
        for line in SHA_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected, rel = line.split(None, 1)
            target = INPUT_ROOT / rel.strip()
            if not target.exists():
                print(f"MISSING (SHA256SUMS): {target.relative_to(ROOT)}", file=sys.stderr)
                errors += 1
                continue
            got = sha256_file(target)
            if got != expected:
                print(f"CHECKSUM MISMATCH: {target.relative_to(ROOT)}", file=sys.stderr)
                errors += 1
            checked += 1
        print(f"      SHA256SUMS.txt verified: {checked - min(errors, checked)}/{checked} OK.")

    # Check scenario completeness
    base_names = {p.name for p in BASE_INPUT.glob("*.csv")}
    scen_dirs = sorted(p for p in SCENARIOS_DIR.iterdir() if p.is_dir())
    for sdir in scen_dirs:
        absent = load_absent_files(sdir)
        sinp = sdir / "input"
        present = {p.name for p in sinp.glob("*.csv")}
        missing = (base_names - absent) - present
        if missing:
            print(f"MISSING in {sdir.name}: {sorted(missing)[:5]}", file=sys.stderr)
            errors += 1

    # Check figure links
    for item in load_figure_links():
        dst = ROOT / item["dst"]
        if not dst.exists():
            print(f"MISSING figure input: {item['dst']}", file=sys.stderr)
            errors += 1

    if errors:
        print(f"Verification failed with {errors} issue(s). Run: python setup_data.py", file=sys.stderr)
        return 1
    return 0


def do_clean() -> int:
    removed = 0

    # 1. Remove unpacked siblings of every .gz file
    for gz in find_gz_files():
        out = gz.with_suffix("")
        if out.exists():
            out.unlink()
            removed += 1

    # 2. Remove figure model_inputs links
    for item in load_figure_links():
        dst = ROOT / item["dst"]
        if dst.exists():
            dst.unlink()
            removed += 1

    # 3. Remove scenario CSVs identical to base CSVs
    base_hashes = {
        p.name: sha256_file(p) for p in BASE_INPUT.glob("*.csv") if p.is_file()
    }
    # Also know the 4 base .gz stems (already deleted above; check against manifest or base_gz)
    base_gz_names = {p.name[:-3] for p in BASE_INPUT.glob("*.csv.gz")}
    for sdir in sorted(p for p in SCENARIOS_DIR.iterdir() if p.is_dir()):
        sinp = sdir / "input"
        if not sinp.exists():
            continue
        scen_gz_names = {p.name[:-3] for p in sinp.glob("*.csv.gz")}
        for csv_p in list(sinp.glob("*.csv")):
            name = csv_p.name
            if name in scen_gz_names:
                csv_p.unlink()
                removed += 1
            elif name in base_gz_names:
                # Base large CSV was linked here (not overridden by a .csv.gz)
                csv_p.unlink()
                removed += 1
            elif name in base_hashes and sha256_file(csv_p) == base_hashes[name]:
                csv_p.unlink()
                removed += 1

    print(f"Cleaned {removed} unpacked/linked files.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify unpacked data without modifying files.")
    parser.add_argument("--clean", action="store_true", help="Remove unpacked and hardlinked files.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing unpacked files.")
    parser.add_argument("--copy", action="store_true", help="Copy files instead of creating hardlinks.")
    args = parser.parse_args()

    if args.clean:
        return do_clean()
    if args.check:
        return verify_all()
    return do_unpack(force=args.force, force_copy=args.copy)


if __name__ == "__main__":
    raise SystemExit(main())
