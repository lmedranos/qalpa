#!/usr/bin/env python
"""Place a trajectory row at a chosen KDE density percentile.

Scans HLgap (and optionally a few atom counts) and reports which value puts the point at the
requested percentile of the initial dataset's own leave-one-out density -- the same quantity
al.density.density_percentiles is expressed in, so the result is directly comparable to the
band printed by the plan block.

Run from the repository root (needs only numpy, h5py, PyYAML; it imports src.utils.kde_plan,
which is pure numpy, so no omegaconf / hydra is required):

    python src/scripts/kde_place_row.py --experiment aqm7x2_0 --atnum 50 --embd -1.65 --percentile 2

To check where the rows of an existing trajectory sit, pass --check instead of a scan:

    python src/scripts/kde_place_row.py --experiment aqm7x2_0 --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

def _load_kde_plan():
    """Load src/utils/kde_plan.py on its own: importing the src package runs src/__init__.py, which pulls in
    openbabel, torch and the rest of the pipeline."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("kde_plan", REPO / "src" / "utils" / "kde_plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PropertyDensity = _load_kde_plan().PropertyDensity

NUM_ATOMS_PROP = "atNUM"


def load_config(experiment: str) -> dict:
    import yaml

    path = REPO / "Experiments" / experiment / "configs" / "experiment_config.yaml"
    if not path.is_file():
        raise SystemExit(f"No experiment config at {path}")
    return yaml.safe_load(path.read_text()) or {}


def plan_names(cfg: dict) -> list:
    """Conditioning properties plus atNUM, in the order the plan block uses."""
    props = list((cfg.get("EQdiffParam") or {}).get("properties_list") or [])
    if not props:
        raise SystemExit("EQdiffParam.properties_list is empty in the experiment config")
    return props + [NUM_ATOMS_PROP]


def load_initial_props(hdf5_path, names) -> np.ndarray:
    """Labelled properties of the initial dataset, exactly as src.utils.al_state.load_state reads them."""
    import h5py

    rows = []
    with h5py.File(hdf5_path, "r") as f:
        for top in f:
            top_grp = f[top]
            if not isinstance(top_grp, h5py.Group):
                continue
            for name in top_grp:
                mol = top_grp[name]
                if not isinstance(mol, h5py.Group):
                    continue
                row = np.full(len(names), np.nan)
                for j, prop in enumerate(names):
                    if prop not in mol:
                        continue
                    if prop == NUM_ATOMS_PROP:
                        row[j] = float(mol[prop].shape[0])      # atNUM holds one entry per atom
                    else:
                        row[j] = float(np.asarray(mol[prop]).reshape(-1)[0])
                rows.append(row)
    if not rows:
        raise SystemExit(f"No molecules found in {hdf5_path}")
    props = np.vstack(rows)
    keep = np.isfinite(props).all(axis=1)
    print(f"  {int(keep.sum())} of {len(props)} molecules in {Path(hdf5_path).name} have all of {names}")
    return props[keep]


def build_density(props: np.ndarray, names, bandwidth) -> PropertyDensity:
    min_bw = np.array([1.0 if p == NUM_ATOMS_PROP else 0.0 for p in names])
    return PropertyDensity(props, bandwidth=bandwidth, min_bandwidth=min_bw)


def reference_densities(dens: PropertyDensity, cache: Path, max_ref) -> np.ndarray:
    """Leave-one-out densities of the fitted points, from the pipeline's cache when it matches."""
    n = len(dens.Z)
    if cache is not None and cache.exists():
        ref = np.load(cache)
        if len(ref) == n:
            print(f"  Reference densities loaded from {cache} ({n} molecules)")
            return np.sort(ref)
        print(f"  {cache} holds {len(ref)} values but the KDE was fitted on {n}; recomputing")
    if max_ref and n > max_ref:
        # a random subsample gives percentiles good to well under 0.1 % at 20k points, in a fraction of the time
        idx = np.random.default_rng(0).choice(n, size=int(max_ref), replace=False)
        sub = PropertyDensity(dens.Z[idx] * dens.scale + dens.center, bandwidth="scott",
                              min_bandwidth=dens.h * dens.scale)
        print(f"  Computing reference densities on a random subsample of {len(idx)} of {n} molecules ...")
        return np.sort(sub.reference_density())
    print(f"  Computing reference densities for {n} molecules (O(n^2); this is the slow step) ...")
    ref = dens.reference_density()
    if cache is not None:
        np.save(cache, ref)
        print(f"  Saved to {cache}")
    return np.sort(ref)


def percentile_of(ref_sorted: np.ndarray, density) -> np.ndarray:
    """Percentile rank (0-100) among the initial dataset's own densities, as DensityReference.percentile does."""
    return 100.0 * np.searchsorted(ref_sorted, np.asarray(density, dtype=float), side="right") / len(ref_sorted)


def find_cache(experiment: str, explicit) -> Path:
    if explicit:
        return Path(explicit)
    # the plan block keeps it next to al_state.json, i.e. in Experiments/<experiment>/ (al_config.al_paths)
    return REPO / "Experiments" / experiment / "density_reference.npy"


def read_trajectory(experiment: str, names) -> np.ndarray:
    paths = sorted((REPO / "Experiments" / experiment / "configs").glob("trajectory_*.csv"))
    paths = [p for p in paths if p.suffix == ".csv"]
    if not paths:
        raise SystemExit(f"No trajectory_*.csv in Experiments/{experiment}/configs")
    lines = [l.strip() for l in paths[0].read_text().splitlines() if l.strip()]
    header = [h.strip() for h in lines[0].split(",")]
    cols = [header.index(n) for n in names]
    rows = np.array([[float(v.split(",")[c]) for c in cols] for v in lines[1:]])
    print(f"  Trajectory: {paths[0]}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, help="experiment name, e.g. aqm7x2_0")
    ap.add_argument("--percentile", type=float, default=2.0, help="target density percentile (default 2)")
    ap.add_argument("--atnum", type=float, nargs="*", default=None,
                    help="atom count(s) to try, e.g. --atnum 48 49 50 51 52")
    ap.add_argument("--embd", type=float, default=None, help="eMBD of the new row")
    ap.add_argument("--hlgap-range", type=float, nargs=2, default=(1.5, 5.5), help="HLgap scan range")
    ap.add_argument("--hlgap-step", type=float, default=0.01, help="HLgap scan step (default 0.01)")
    ap.add_argument("--check", action="store_true", help="only report the percentile of each existing trajectory row")
    ap.add_argument("--reference-hdf5", default=None, help="override the initial dataset (default base_dataset_path)")
    ap.add_argument("--cache", default=None, help="override the density_reference.npy path")
    ap.add_argument("--max-ref", type=int, default=0,
                    help="subsample this many molecules for the reference densities when no cache matches "
                         "(0 = use them all)")
    args = ap.parse_args()

    cfg = load_config(args.experiment)
    names = plan_names(cfg)
    # the plan block uses the experiment's copy of the initial dataset (DataManager.input_hdf5)
    inputs = sorted((REPO / "Data" / args.experiment / "hdf5").glob("*-input.hdf5"))
    ref_hdf5 = args.reference_hdf5 or (str(inputs[0]) if inputs else cfg.get("base_dataset_path"))
    if not ref_hdf5 or not Path(ref_hdf5).exists():
        raise SystemExit(f"Initial dataset not found: {ref_hdf5}")
    bandwidth = ((cfg.get("al") or {}).get("density") or {}).get("bandwidth", "scott")

    print(f"Experiment {args.experiment}: axes {names}, bandwidth {bandwidth!r}")
    props = load_initial_props(ref_hdf5, names)
    dens = build_density(props, names, bandwidth)
    print(f"  Standardization center {np.round(dens.center, 4).tolist()}, "
          f"scale {np.round(dens.scale, 4).tolist()}, bandwidth {np.round(dens.h, 4).tolist()}")
    ref_sorted = reference_densities(dens, find_cache(args.experiment, args.cache), args.max_ref)

    pct_cfg = ((cfg.get("al") or {}).get("density") or {}).get("density_percentiles")
    if pct_cfg:
        lo, hi = np.percentile(ref_sorted, [float(pct_cfg[0]), float(pct_cfg[1])])
        print(f"  Configured density band {list(pct_cfg)} -> [{lo:.4e}, {hi:.4e}]")

    if args.check:
        rows = read_trajectory(args.experiment, names)
        pcts = percentile_of(ref_sorted, dens.density(rows))
        print("\n row | " + " | ".join(f"{n:>8}" for n in names) + " |  percentile")
        for i, (row, p) in enumerate(zip(rows, pcts)):
            print(f" {i:>3} | " + " | ".join(f"{v:8.3f}" for v in row) + f" | {p:9.3f} %")
        return

    if args.embd is None or not args.atnum:
        raise SystemExit("Pass --embd and at least one --atnum (or use --check)")

    grid = np.arange(args.hlgap_range[0], args.hlgap_range[1] + 1e-9, args.hlgap_step)
    i_hl = names.index("HLgap") if "HLgap" in names else 0
    i_mb = names.index("eMBD") if "eMBD" in names else 1
    i_at = names.index(NUM_ATOMS_PROP)

    print(f"\nScanning HLgap in [{grid[0]:.2f}, {grid[-1]:.2f}] step {args.hlgap_step} "
          f"for percentile {args.percentile} at eMBD {args.embd}")
    print("\n  atNUM |  HLgap | percentile |      density")
    best = []
    for at in args.atnum:
        pts = np.zeros((len(grid), len(names)))
        pts[:, i_hl] = grid
        pts[:, i_mb] = args.embd
        pts[:, i_at] = at
        d = dens.density(pts)
        p = percentile_of(ref_sorted, d)
        # the density rises towards the bulk of the data, so a target percentile is met on both flanks;
        # keep the one closest to the trajectory's own HLgap range by reporting every local best
        k = int(np.argmin(np.abs(p - args.percentile)))
        best.append((at, grid[k], p[k], d[k]))
        print(f"  {at:6.0f} | {grid[k]:6.2f} | {p[k]:9.3f} % | {d[k]:12.5e}")

    at, hl, p, _ = min(best, key=lambda r: abs(r[2] - args.percentile))
    row = [0.0] * len(names)
    row[i_hl], row[i_mb], row[i_at] = hl, args.embd, at
    print(f"\nClosest to {args.percentile} %: " + ", ".join(f"{n}={v:g}" for n, v in zip(names, row))
          + f"  ({p:.3f} %)")
    print("CSV row (add SAScore to match the trajectory file's columns): "
          + ",".join(f"{v:g}" for v in row))


if __name__ == "__main__":
    main()
