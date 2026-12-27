#!/usr/bin/env python3
"""Run one, several, or all 46 MSEA PHS scenarios with finance-aware PREP-SHOT.

Usage examples:
    python run_scenarios.py --list
    python run_scenarios.py CONSTRAINED
    python run_scenarios.py CONSTRAINED UNCONSTRAINED PPP PPP_derisk PPP_RDF MITIGATION
    python run_scenarios.py --all --jobs 4 --copy-to-figures
    python run_scenarios.py CONSTRAINED --solver highs_matrix

Before running, unpack the compressed inputs once:
    python setup_data.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT_ROOT = ROOT / "inputs" / "input_v3_20261223"
SCENARIOS_DIR = INPUT_ROOT / "scenarios"
FIGURES_DATA_DIR = ROOT / "figures" / "data_v3_20261223"

INSTALL_HINT = (
    'pip install "prepshot @ git+https://github.com/PREP-NexT/PREP-SHOT.git@8fdb755"'
)


def discover_scenarios() -> dict[str, Path]:
    mapping: dict[str, Path] = {"CONSTRAINED": INPUT_ROOT}
    if SCENARIOS_DIR.is_dir():
        for d in sorted(SCENARIOS_DIR.iterdir()):
            if d.is_dir() and (d / "config.json").exists():
                mapping[d.name] = d
    return mapping


def ensure_unpacked(scen_dir: Path) -> None:
    inflow = scen_dir / "input" / "reservoir_inflow.csv"
    if not inflow.exists():
        raise FileNotFoundError(
            f"Missing unpacked input {inflow}. Run `python setup_data.py` first."
        )


def ensure_prepshot_installed() -> None:
    if importlib.util.find_spec("prepshot") is None:
        raise RuntimeError(
            "PREP-SHOT is not installed in the active Python environment.\n"
            f"Install the exact revision used in this study with:\n  {INSTALL_HINT}"
        )


def run_one(
    name: str,
    scen_dir: Path,
    solver: str | None = None,
    copy_to_figures: bool = False,
) -> tuple[str, int, float]:
    ensure_unpacked(scen_dir)
    t0 = time.time()

    tmp_cfg = None
    try:
        if solver:
            cfg = json.loads((scen_dir / "config.json").read_text(encoding="utf-8"))
            cfg["solver_parameters"]["solver"] = solver
            fd, tmp_path = tempfile.mkstemp(prefix=f"cfg_{name}_", suffix=".json", dir=scen_dir)
            os.close(fd)
            tmp_cfg = Path(tmp_path)
            tmp_cfg.write_text(json.dumps(cfg, indent=4) + "\n", encoding="utf-8")
            cmd = [
                sys.executable,
                "-c",
                (
                    "from prepshot.set_up import initialize_environment; "
                    "from prepshot.model import create_model; "
                    "from prepshot.solver import solve_model; "
                    "from prepshot.output_data import save_result; "
                    f"p = initialize_environment({{'filepath': {str(scen_dir)!r}, "
                    f"'config_filename': {str(tmp_cfg)!r}, "
                    f"'params_filename': {str(scen_dir / 'params.json')!r}}}); "
                    "m = create_model(p); "
                    "ok = solve_model(m, p); "
                    "save_result(m) if ok else exit(2)"
                ),
            ]
        else:
            cmd = [sys.executable, "-m", "prepshot"]

        proc = subprocess.run(cmd, cwd=str(scen_dir))
        rc = proc.returncode
        if rc == 0 and copy_to_figures:
            cfg = json.loads((scen_dir / "config.json").read_text(encoding="utf-8"))
            out_nc = (
                scen_dir
                / cfg["general_parameters"]["output_folder"]
                / f"{cfg['general_parameters']['output_filename']}.nc"
            )
            if out_nc.exists():
                FIGURES_DATA_DIR.mkdir(parents=True, exist_ok=True)
                dst = FIGURES_DATA_DIR / out_nc.name
                shutil.copy2(out_nc, dst)
        return name, rc, time.time() - t0
    finally:
        if tmp_cfg and tmp_cfg.exists():
            tmp_cfg.unlink()


def main() -> int:
    scenarios = discover_scenarios()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="Scenario name(s) to run (e.g. CONSTRAINED MITIGATION).")
    parser.add_argument("--list", action="store_true", help="List all available scenarios and exit.")
    parser.add_argument("--all", action="store_true", help="Run all 46 scenarios.")
    parser.add_argument("--core", action="store_true", help="Run the 6 core scenarios (CONSTRAINED, UNCONSTRAINED, PPP, PPP_derisk, PPP_RDF, MITIGATION).")
    parser.add_argument("--jobs", type=int, default=1, help="Number of concurrent scenario processes (default: 1).")
    parser.add_argument("--solver", type=str, default=None, help="Optional solver override (e.g. gurobi, highs, highs_matrix).")
    parser.add_argument("--copy-to-figures", action="store_true", help="Copy solved .nc results into figures/data_v3_20261223/.")
    args = parser.parse_args()

    if args.list:
        print(f"Available scenarios ({len(scenarios)}):")
        for k in scenarios:
            print(f"  {k}")
        return 0

    if args.all:
        targets = list(scenarios.keys())
    elif args.core:
        targets = ["CONSTRAINED", "UNCONSTRAINED", "PPP", "PPP_derisk", "PPP_RDF", "MITIGATION"]
    elif args.names:
        targets = args.names
    else:
        parser.print_help()
        return 1

    unknown = [t for t in targets if t not in scenarios]
    if unknown:
        print(f"Unknown scenario(s): {unknown}. Use --list to see valid names.", file=sys.stderr)
        return 1

    ensure_prepshot_installed()
    print(f"Running {len(targets)} scenario(s) with jobs={args.jobs}, solver={args.solver or 'config default'}...")
    failed = []
    if args.jobs <= 1 or len(targets) == 1:
        for name in targets:
            print(f"\n=== Starting {name} ===")
            n, rc, dt = run_one(name, scenarios[name], solver=args.solver, copy_to_figures=args.copy_to_figures)
            status = "OK" if rc == 0 else f"FAILED (rc={rc})"
            print(f"=== Finished {n}: {status} in {dt:.1f}s ===")
            if rc != 0:
                failed.append(n)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = {
                pool.submit(run_one, name, scenarios[name], args.solver, args.copy_to_figures): name
                for name in targets
            }
            for fut in concurrent.futures.as_completed(futs):
                n, rc, dt = fut.result()
                status = "OK" if rc == 0 else f"FAILED (rc={rc})"
                print(f"Finished {n}: {status} in {dt:.1f}s")
                if rc != 0:
                    failed.append(n)

    if failed:
        print(f"\nFailed scenarios ({len(failed)}): {failed}", file=sys.stderr)
        return 1
    print(f"\nAll {len(targets)} scenario(s) completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
