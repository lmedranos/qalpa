#!/usr/bin/env python
"""Structural similarity of screened molecules to the generator's training molecules.

For every molecule that passed the score filter and got a QM result in an iteration (the rows of
<iter_dir>/prop_filter_properties.csv; geometries in <iter_dir>/deduplicated/), compute

  - nns_initial : nearest-neighbour Tanimoto similarity to the initial dataset (dataset_0)
  - nns_al      : nearest-neighbour Tanimoto similarity to the AL molecules added in earlier iterations
                  (the hits of iterations < n, i.e. what model_iter_n was fine-tuned on besides dataset_0)
  - exact_*     : identical connectivity graph in that reference (Tanimoto 1 does not imply identity)
  - scaffold    : Bemis-Murcko scaffold, and whether it occurs in each reference
  - baseline    : size-matched in-distribution reference -- the leave-one-out NNS of initial-dataset molecules
                  with a similar HEAVY-atom count, against the rest of the initial dataset. Matching on the total
                  atom count would compare unlike molecules: at 23 atoms the initial dataset is QM7-X (<= 7 heavy
                  atoms, ~13 H) while low-HLgap targets yield unsaturated molecules with ~14 heavy atoms.

Molecular graphs are built exactly as the dedup block builds them (src.pipeline_blocks.dedup_molecules.
connectivity_key): bonds perceived from 3D coordinates, every bond single, every H explicit. The geometries
are not optimized, so bond orders are not assigned. Before fingerprinting the explicit H atoms are folded
into per-atom H counts, which the Morgan invariants include, so saturation is still encoded.
Fingerprints: Morgan radius 2, 2048 bits (ECFP4-like).

Run from the repository root with an environment that has RDKit (e.g. env-qalpa-forward):

    python src/scripts/similarity_analysis.py --experiments aqm7x2_0 aqm7x_rand2_0 aqm7x_base_0 --iterations 0 1 2

Writes, per experiment, results/similarity_molecules.csv and results/similarity_summary.csv, and prints a
comparison table.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

warnings.filterwarnings("ignore")
from rdkit import Chem, DataStructs, RDLogger                      # noqa: E402
from rdkit.Chem import AllChem                                     # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold                    # noqa: E402

RDLogger.DisableLog("rdApp.*")

from src.pipeline_blocks.dedup_molecules import connectivity_key, read_xyz   # noqa: E402

RADIUS, NBITS = 2, 2048
BIN = 3                     # heavy-atom-count bin width for the size-matched baseline
BASELINE_PER_BIN = 300      # initial-dataset molecules sampled per bin for the baseline


# ----------------------------------------------------------------------------- graphs and fingerprints
def heavy_mol(key: str):
    """Heavy-atom graph of a connectivity key (explicit H folded into H counts); None if unparsable."""
    m = Chem.MolFromSmiles(key, sanitize=False)
    if m is None:
        return None, 0
    n_atoms = m.GetNumAtoms()                       # explicit H are atoms in an unsanitized parse
    for a in m.GetAtoms():
        # the key lists every H explicitly; without this, unbracketed atoms would be topped up with implicit H
        # to their default valence and the H count (our only trace of unsaturation) would be lost
        a.SetNoImplicit(True)
    m.UpdatePropertyCache(strict=False)
    m = Chem.RemoveHs(m, sanitize=False)
    m.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(m)
    return m, n_atoms


def fingerprint(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, RADIUS, nBits=NBITS)


def scaffold(m) -> str:
    """Bemis-Murcko scaffold SMILES ('' for acyclic molecules, None if it cannot be computed)."""
    try:
        if m.GetRingInfo().NumRings() == 0:
            return ""
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m), canonical=True, isomericSmiles=False)
    except Exception:
        return None


class Reference:
    """Fingerprints, keys and scaffolds of a reference set of connectivity keys."""

    def __init__(self, keys, name: str):
        self.name = name
        self.keys, self.fps, self.nheavy, self.scaffolds = [], [], [], set()
        for k in keys:
            m, n = heavy_mol(k)
            if m is None:
                continue
            self.keys.append(k)
            self.fps.append(fingerprint(m))
            self.nheavy.append(m.GetNumAtoms())
            s = scaffold(m)
            if s:
                self.scaffolds.add(s)
        self.keyset = set(self.keys)
        self.nheavy = np.asarray(self.nheavy)

    def __len__(self):
        return len(self.fps)

    def nns(self, fp, exclude: int = -1) -> tuple:
        """(max Tanimoto, index of the nearest neighbour); exclude one index (leave-one-out)."""
        if not self.fps:
            return float("nan"), -1
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, self.fps))
        if exclude >= 0:
            sims[exclude] = -1.0
        j = int(np.argmax(sims))
        return float(sims[j]), j


# ----------------------------------------------------------------------------- data access
def input_hdf5(exp: str) -> Path:
    hits = sorted((REPO / "Data" / exp / "hdf5").glob("*-input.hdf5"))
    if not hits:
        raise SystemExit(f"No *-input.hdf5 under Data/{exp}/hdf5")
    return hits[0]


def initial_keys(exp: str) -> list:
    """Connectivity keys of the initial dataset, from the dedup block's cache (computed if missing)."""
    path = input_hdf5(exp)
    cache = path.with_name(path.stem + ".connectivity.json")
    if cache.exists():
        return sorted(json.loads(cache.read_text())["keys"])
    from src.pipeline_blocks.dedup_molecules import initial_keys as compute
    return sorted(compute(path))


def screened(exp: str, it: int) -> list:
    """Rows of prop_filter_properties.csv with a valid QM result, plus their geometry file."""
    d = REPO / "Data" / exp / f"iter_{it}"
    csv_path = d / "prop_filter_properties.csv"
    if not csv_path.exists():
        print(f"  {exp} iter {it}: no prop_filter_properties.csv, skipped")
        return []
    rows = []
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            if r["status"] == "no_valid_qm":
                continue
            xyz = d / "deduplicated" / f"{r['molecule']}.xyz"
            if not xyz.exists():
                xyz = next(iter(d.glob(f"*/{r['molecule']}.xyz")), None)
            if xyz is None:
                continue
            rows.append({"molecule": r["molecule"], "target_id": int(r["target_id"]),
                         "hit": int(r["hit"]) == 1 and r["status"] == "kept", "xyz": xyz})
    return rows


def key_of(xyz) -> str:
    z, p = read_xyz(xyz)
    return connectivity_key(z, p)


# ----------------------------------------------------------------------------- analysis
def size_baseline(ref: Reference, sizes, rng) -> dict:
    """Median leave-one-out NNS of initial molecules per heavy-atom-count bin (only bins the queries need)."""
    out = {}
    bins = sorted({int(n) // BIN for n in sizes})
    for b in bins:
        idx = np.flatnonzero(ref.nheavy // BIN == b)
        if len(idx) < 2:
            continue
        pick = rng.choice(idx, size=min(BASELINE_PER_BIN, len(idx)), replace=False)
        vals = [ref.nns(ref.fps[i], exclude=int(i))[0] for i in pick]
        out[b] = {"median": float(np.median(vals)), "n_ref_in_bin": int(len(idx)), "n_sampled": int(len(pick))}
    return out


def internal_diversity(fps) -> float:
    if len(fps) < 2:
        return float("nan")
    d = []
    for i in range(len(fps) - 1):
        d.extend(1.0 - np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])))
    return float(np.mean(d))


def summarize(rows, baseline) -> dict:
    if not rows:
        return {"n": 0}
    nns_i = np.array([r["nns_initial"] for r in rows])
    nns_a = np.array([r["nns_al"] for r in rows])
    base = np.array([baseline.get(r["nheavy"] // BIN, {}).get("median", np.nan) for r in rows])
    cyc = [r for r in rows if r["scaffold"]]
    return {
        "n": len(rows),
        "median_atoms": float(np.median([r["natoms"] for r in rows])),
        "median_heavy": float(np.median([r["nheavy"] for r in rows])),
        "median_nns_initial": float(np.median(nns_i)),
        "size_matched_baseline": float(np.nanmedian(base)) if np.isfinite(base).any() else float("nan"),
        "median_excess_vs_baseline": float(np.nanmedian(nns_i - base)) if np.isfinite(base).any() else float("nan"),
        "frac_nns_initial_gt_0.6": float(np.mean(nns_i > 0.6)),
        "frac_nns_initial_gt_0.8": float(np.mean(nns_i > 0.8)),
        "median_nns_al": float(np.nanmedian(nns_a)) if np.isfinite(nns_a).any() else float("nan"),
        "frac_nns_al_gt_0.8": float(np.mean(nns_a > 0.8)) if np.isfinite(nns_a).any() else float("nan"),
        "exact_in_initial": int(sum(r["exact_initial"] for r in rows)),
        "exact_in_al": int(sum(r["exact_al"] for r in rows)),
        "frac_acyclic": float(np.mean([r["scaffold"] == "" for r in rows])),
        "frac_novel_scaffold": (float(np.mean([not (r["scaffold_in_initial"] or r["scaffold_in_al"]) for r in cyc]))
                                if cyc else float("nan")),
        "internal_diversity": internal_diversity([r["fp"] for r in rows]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", required=True)
    ap.add_argument("--iterations", type=int, nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    initial_cache = {}
    comparison = []
    for exp in args.experiments:
        src = str(input_hdf5(exp).resolve())
        if src not in initial_cache:
            keys = initial_keys(exp)
            print(f"Initial dataset {Path(src).name}: fingerprinting {len(keys)} distinct connectivities ...")
            initial_cache[src] = Reference(keys, "initial")
        init = initial_cache[src]

        per_mol, al_keys = [], []          # al_keys: hit keys of earlier iterations (training data of later models)
        wanted = set(args.iterations)
        for it in range(max(wanted) + 1):
            rows = screened(exp, it)
            if it not in wanted:
                # not analysed, but its hits are training data of every later model: keep them as AL reference
                al_keys += [k for k in (key_of(r["xyz"]) for r in rows if r["hit"]) if k]
                continue
            al = Reference(sorted(set(al_keys)), "al") if al_keys else None
            for r in rows:
                k = key_of(r["xyz"])
                m, n = heavy_mol(k) if k else (None, 0)
                if m is None:
                    continue
                fp = fingerprint(m)
                s_i, j_i = init.nns(fp)
                s_a, j_a = al.nns(fp) if al else (float("nan"), -1)
                sc = scaffold(m)
                per_mol.append({
                    "experiment": exp, "iteration": it, "molecule": r["molecule"], "target_id": r["target_id"],
                    "hit": r["hit"], "natoms": n, "nheavy": m.GetNumAtoms(), "key": k, "fp": fp,
                    "nns_initial": s_i, "nn_initial_key": init.keys[j_i] if j_i >= 0 else "",
                    "nns_al": s_a, "nn_al_key": al.keys[j_a] if al and j_a >= 0 else "",
                    "exact_initial": k in init.keyset, "exact_al": bool(al and k in al.keyset),
                    "scaffold": sc if sc is not None else "",
                    "scaffold_in_initial": bool(sc) and sc in init.scaffolds,
                    "scaffold_in_al": bool(sc) and al is not None and sc in al.scaffolds,
                })
            al_keys += [p["key"] for p in per_mol if p["iteration"] == it and p["hit"]]
            print(f"  {exp} iter {it}: {sum(p['iteration'] == it for p in per_mol)} screened molecules "
                  f"({sum(p['iteration'] == it and p['hit'] for p in per_mol)} hits)")

        baseline = size_baseline(init, [p["nheavy"] for p in per_mol], rng)

        out_dir = REPO / "Experiments" / exp / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        cols = [c for c in per_mol[0] if c not in ("fp",)] + ["baseline_nns"] if per_mol else []
        with (out_dir / "similarity_molecules.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for p in per_mol:
                row = {c: p[c] for c in cols if c != "baseline_nns"}
                row["baseline_nns"] = baseline.get(p["nheavy"] // BIN, {}).get("median", "")
                w.writerow(row)

        summary = []
        for it in sorted(args.iterations):
            for group, sel in (("hits", lambda p: p["hit"]), ("non_hits", lambda p: not p["hit"]),
                               ("all_screened", lambda p: True)):
                rows = [p for p in per_mol if p["iteration"] == it and sel(p)]
                s = {"experiment": exp, "iteration": it, "group": group, **summarize(rows, baseline)}
                summary.append(s)
                comparison.append(s)
        keys = sorted({k for s in summary for k in s}, key=lambda k: list(summary[0]).index(k)
                      if k in summary[0] else 99)
        with (out_dir / "similarity_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(summary)
        with (out_dir / "similarity_baseline.json").open("w") as f:
            json.dump({f"{b * BIN}-{b * BIN + BIN - 1} heavy atoms": v for b, v in sorted(baseline.items())}, f, indent=2)
        print(f"  wrote {out_dir}/similarity_molecules.csv, similarity_summary.csv, similarity_baseline.json")

    fmt = lambda v: "   -  " if v is None or (isinstance(v, float) and not np.isfinite(v)) else (
        f"{v:6.3f}" if isinstance(v, float) else f"{v:6d}")
    print("\n experiment     it group         n  atoms heavy  NNSinit  base  excess  >0.8  NNS_AL  exactAL  novelScaf  diversity")
    for s in comparison:
        if not s.get("n"):
            continue
        print(f" {s['experiment']:<14} {s['iteration']:>2} {s['group']:<12} {s['n']:>4} {s['median_atoms']:6.0f} {s['median_heavy']:5.0f}  "
              f"{fmt(s['median_nns_initial'])} {fmt(s['size_matched_baseline'])} {fmt(s['median_excess_vs_baseline'])} "
              f"{fmt(s['frac_nns_initial_gt_0.8'])} {fmt(s['median_nns_al'])}  {s['exact_in_al']:>5}    "
              f"{fmt(s['frac_novel_scaffold'])}    {fmt(s['internal_diversity'])}")


if __name__ == "__main__":
    main()
