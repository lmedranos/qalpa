"""Per-iteration bookkeeping and the study report of an active-learning experiment.

Every block records what it did in <iter_dir>/iteration_summary.json (update_stage): how many molecules it left,
which generator checkpoint was used, which geometry/property methods ran. write_report then rebuilds, from the
summaries of all iterations, the study report next to the experiment's configs/ folder:

  <experiment>/results/al_report.md   - methods, molecules per iteration and filter, per-iteration details
  <experiment>/results/al_summary.csv - the same numbers, one row per iteration

Both are rewritten at the end of every forward and backward step, so they always reflect the whole study.
Iterations (or stages) that ran before this bookkeeping existed are reconstructed from the files the blocks leave
behind (candidates_meta.json, dedup_report.csv, score_screen_summary.json, prop_filter_report.json, HDF5 groups).
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

SUMMARY_FILE = "iteration_summary.json"
REPORT_MD = "al_report.md"
REPORT_CSV = "al_summary.csv"
AL_GROUP_PREFIX = "G-active-loop-"

# pipeline block -> stage key in iteration_summary.json (split and train both describe the model)
BLOCK_STAGE = {"split": "train", "train": "train", "generate": "generate", "dedup": "dedup",
               "score_filter": "score_filter", "relax_geo": "relax_geo", "prop_calc": "prop_calc",
               "prop_filter": "prop_filter", "hdf5": "hdf5"}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- iteration_summary.json

def read_summary(iter_dir) -> dict:
    path = Path(iter_dir) / SUMMARY_FILE
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _write_summary(iter_dir, data: dict) -> None:
    path = Path(iter_dir) / SUMMARY_FILE
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(path)


def update_stage(iter_dir, iteration: int, stage: str, **fields) -> None:
    """Record (replace) one stage of an iteration, e.g. update_stage(d, 1, "score_filter", n_out=559)."""
    data = read_summary(iter_dir)
    data["iteration"] = int(iteration)
    data.setdefault("stages", {})[stage] = {**fields, "time": _now()}
    _write_summary(iter_dir, data)


def update_info(iter_dir, iteration: int, **fields) -> None:
    """Record iteration-level information (methods, mode, notes)."""
    data = read_summary(iter_dir)
    data["iteration"] = int(iteration)
    data.update(fields)
    _write_summary(iter_dir, data)


def clear_stages(iter_dir, blocks) -> None:
    """Forget the stages of the blocks about to (re)run, so a restart leaves no numbers from an earlier attempt."""
    data = read_summary(iter_dir)
    stages = data.get("stages", {})
    keys = {BLOCK_STAGE[b] for b in blocks if b in BLOCK_STAGE}
    if any(k in stages for k in keys):
        for k in keys:
            stages.pop(k, None)
        _write_summary(iter_dir, data)


def count_xyz(directory) -> int:
    d = Path(directory)
    return sum(1 for f in d.iterdir() if f.is_file() and f.suffix == ".xyz") if d.is_dir() else 0


# --------------------------------------------------------------------------- molecules added per iteration

def hdf5_group_size(hdf5_path, iteration: int) -> Optional[int]:
    """Number of molecules in G-active-loop-<iteration> of an HDF5 file; None if the file or the group is absent.

    run_to_hdf5 always creates the group, so an empty group means the backward step ran and added nothing, while an
    absent group means it has not (yet) written this iteration."""
    path = Path(hdf5_path)
    if not path.is_file():
        return None
    try:
        import h5py
        with h5py.File(path, "r") as h5:
            name = f"{AL_GROUP_PREFIX}{int(iteration)}"
            return len(h5[name]) if name in h5 else None
    except (OSError, KeyError):
        return None


def molecules_added(data_dir, iteration: int, output_hdf5=None) -> Optional[int]:
    """Molecules iteration `iteration` added to the training data (its backward step), or None if unknown/not run.

    Read from its iteration_summary.json, else from its per-iteration HDF5, else from its group in the output HDF5.
    """
    iter_dir = Path(data_dir) / f"iter_{int(iteration)}"
    stage = read_summary(iter_dir).get("stages", {}).get("hdf5")
    if stage and stage.get("n_added") is not None:
        return int(stage["n_added"])
    n = hdf5_group_size(iter_dir / "hdf5" / "output.hdf5", iteration)
    if n is None and output_hdf5 is not None:
        n = hdf5_group_size(output_hdf5, iteration)
    return n


REUSED_MARKER = "REUSED_MODEL.txt"   # written into model_iter_<n> when training was skipped


def pending_iterations(model_root, n: int) -> list:
    """Iterations whose molecules are not in any training run yet, as seen by the forward step of iteration n.

    model_iter_<t> was trained on the data up to iteration t-1; iterations whose model was reused (REUSED_MARKER)
    did not train. So with t the last iteration before n that trained, iterations t..n-1 are pending.
    """
    t = int(n) - 1
    while t > 0 and (Path(model_root) / f"model_iter_{t}" / REUSED_MARKER).exists():
        t -= 1
    return list(range(max(t, 0), int(n)))


# --------------------------------------------------------------------------- methods

def _fhi_control_summary(control_file) -> str:
    """'PBE0 + MBD' style summary of the xc functional and dispersion keywords of an FHI-aims control file."""
    path = Path(control_file)
    if not path.is_file():
        return ""
    xc, disp = None, []
    for line in path.read_text(errors="ignore").splitlines():
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        key = words[0].lower()
        if key == "xc" and len(words) > 1:
            xc = words[1].upper()
        elif key.startswith("many_body_dispersion"):
            disp.append("MBD-NL" if key.endswith("_nl") else "MBD")
        elif key == "vdw_correction_hirshfeld":
            disp.append("TS")
    parts = [p for p in [xc, " + ".join(dict.fromkeys(disp))] if p]
    return " + ".join(parts)


def _none(value) -> bool:
    return value is None or str(value).strip().lower() in ("", "none", "null")


def geometry_method(cfg) -> str:
    opt = cfg.geometry.get("optimizer")
    if _none(opt):
        return "none (generated geometries used as is)"
    model = cfg.geometry.get("model")
    return f"{opt}" + ("" if _none(model) else f" ({model})")


def property_method(cfg) -> str:
    calc = cfg.properties.get("calculator")
    if _none(calc):
        return "none"
    text = str(calc)
    model = cfg.properties.get("model")
    if not _none(model):
        text += f" ({model})"
    if str(calc) == "FHI-aims":
        control = Path(str(cfg.code_paths.configs)) / "nctr1.in"
        level = _fhi_control_summary(control)
        if level:
            text += f", {level} (control file {control.name})"
    return text


def generator_method(cfg) -> str:
    p = cfg.EQdiffParam
    props = list(p.get("properties_list") or []) if p.get("context_mapping", False) else []
    text = f"EQdiff diffusion model ({Path(str(cfg.EQdiff.train)).parents[1].name}), dataset {p.get('dataset')}"
    text += f", conditioned on {', '.join(map(str, props))}" if props else ", unconditioned"
    if bool(cfg.query.get("fix_num_nodes", True)):
        text += " and the atom count"
    pre = p.get("load_ckpt_from_pretrained")
    src = cfg.get("from_experiment")
    if src:
        text += f"; iteration 0 uses the trained model_iter_0 of experiment {src.get('name')} (not retrained)"
    else:
        text += f"; iteration 0 starts from {'the pretrained checkpoint ' + str(pre) if not _none(pre) else 'scratch'}"
    text += f"; retrained every iteration for {p.get('num_epochs')} epochs"
    if p.get("concat_datasets"):
        text += (f" on dataset_0..n (newest share 1-alpha = {1 - float(p.get('alpha')):.2f}, beta = {p.get('beta')}"
                 + (f", original-data floor {p.get('min_original_share')}" if p.get("min_original_share") is not None else "")
                 + (f", {p.get('samples_per_epoch')} samples/epoch" if p.get("samples_per_epoch") is not None else "")
                 + (f", at most {p.get('max_draws_per_sample'):g} draws per molecule per epoch"
                    if p.get("max_draws_per_sample") is not None else "")
                 + ")")
    return text


def selection_method(cfg, al: dict) -> str:
    if not al.get("enabled"):
        return "no active learning: every molecule is generated at the current trajectory row"
    s = al["query_strategy"]
    if s != "kde_map":
        return f"active learning, strategy {s}"
    if al.get("kde_region", "corridor") == "anchor":
        extra = al.get("anchor_extra_fraction")
        return (f"active learning, kde_map around the current trajectory row (anchor box +/-{al['anchor_box']}, "
                f"{al['anchor_n_targets']} additional targets scored by '{al.get('anchor_score', 'kde')}'"
                + (f", {extra} x num_samples molecules each" if extra is not None else "") + ")")
    return f"active learning, kde_map over the trajectory corridor ({al['targets_per_iter']} targets)"


def screening_method(cfg, al: dict) -> list:
    out = []
    d = al.get("dedup", {}) or {}
    if d.get("enabled"):
        out.append(f"dedup: identical connectivity removed (scope {d.get('scope', 'all')}"
                   + (", also molecules present in the initial dataset" if d.get("against_initial", True) else "") + ")")
    scheme = list(cfg.query.get("filter_scheme") or [])
    if "score" in scheme:
        if str(cfg.query.get("score_reference")) == "initial_mean":
            relax = cfg.query.get("score_relax") or {}
            out.append(f"score filter: QED > mean QED x (1 - {relax.get('QED', 0)}) and SA < mean SA x "
                       f"(1 + {relax.get('SAScore', 0)}) of the initial dataset")
        else:
            out.append(f"score filter: {', '.join(map(str, cfg.query.get('scores') or []))} against the trajectory")
    if "accuracy" in scheme:
        out.append(f"property filter: every conditioning property within {float(cfg.query.filter_threshold):g} x "
                   f"|target| of the molecule's own target")
    return out


def record_methods(iter_dir, iteration: int, cfg, al: dict) -> None:
    update_info(iter_dir, iteration, methods={
        "generator": generator_method(cfg), "selection": selection_method(cfg, al),
        "geometry": geometry_method(cfg), "properties": property_method(cfg)})


# --------------------------------------------------------------------------- reconstruction from files

def _backfill(iter_dir: Path, iteration: int, stages: dict, output_hdf5=None) -> dict:
    """Fill stages missing from iteration_summary.json from the files the blocks leave behind."""
    s = {k: dict(v) for k, v in stages.items()}
    rebuilt = []
    plan_path = iter_dir / "targets.json"
    if "generate" not in s:
        meta = iter_dir / "candidates_meta.json"
        n_req = None
        if plan_path.exists():
            try:
                n_req = sum(int(t["n_samples"]) for t in json.loads(plan_path.read_text())["targets"])
            except (OSError, ValueError, KeyError):
                pass
        if meta.exists():
            try:
                s["generate"] = {"n_requested": n_req, "n_generated": len(json.loads(meta.read_text()))}
                rebuilt.append("generate")
            except (OSError, ValueError):
                pass
    if "dedup" not in s and (iter_dir / "dedup_report.csv").exists():
        from collections import Counter
        with (iter_dir / "dedup_report.csv").open() as f:
            c = Counter(r["status"] for r in csv.DictReader(f))
        s["dedup"] = {"n_in": sum(c.values()), "n_out": c["kept"] + c["no_key"], "duplicate": c["duplicate"],
                      "in_initial": c["in_initial"]}
        rebuilt.append("dedup")
    if "score_filter" not in s and (iter_dir / "score_filtered" / "score_screen_summary.json").exists():
        try:
            c = json.loads((iter_dir / "score_filtered" / "score_screen_summary.json").read_text())["counts"]
            s["score_filter"] = {"n_in": c["total"], "n_out": c["passed"], "qed_fail": c.get("qed_fail"),
                                 "sa_fail": c.get("sa_fail"), "unscored": c.get("unscored")}
            rebuilt.append("score_filter")
        except (OSError, ValueError, KeyError):
            pass
    if "prop_filter" not in s and (iter_dir / "prop_filter_report.json").exists():
        try:
            r = json.loads((iter_dir / "prop_filter_report.json").read_text())
            s["prop_filter"] = {"n_valid_qm": r["evaluated"] + r.get("no_target_kept", 0), "n_hits": r["hits"],
                                "no_valid_qm": r.get("no_valid_qm"), "hit_rate": r.get("hit_rate"),
                                "n_out": r["hits"] + r.get("no_target_kept", 0)}
            rebuilt.append("prop_filter")
        except (OSError, ValueError, KeyError):
            pass
    if "hdf5" not in s:
        n = hdf5_group_size(iter_dir / "hdf5" / "output.hdf5", iteration)
        if n is None and output_hdf5 is not None:
            n = hdf5_group_size(output_hdf5, iteration)
        if n is not None:
            s["hdf5"] = {"n_added": n}
            rebuilt.append("hdf5")
    return s, rebuilt


# --------------------------------------------------------------------------- report

COLUMNS = [("iteration", "Iter"), ("n_targets", "Targets"), ("requested", "Requested"),
           ("generated", "Generated"), ("after_dedup", "After dedup"), ("after_score", "After score filter"),
           ("after_geometry", "After geometry opt."), ("valid_qm", "Valid QM"), ("hits", "Pass property filter"),
           ("added", "Added to HDF5"), ("hit_rate", "Hit rate"), ("yield", "Yield")]


def _fmt(v, pct=False) -> str:
    if v is None:
        return "–"
    if pct:
        return f"{100.0 * float(v):.1f} %"
    return str(v)


def _iteration_row(iter_dir: Path, n: int, output_hdf5, current_iter: int, model_root=None,
                   min_new: int = 6) -> tuple:
    data = read_summary(iter_dir)
    stages, rebuilt = _backfill(iter_dir, n, data.get("stages", {}), output_hdf5)
    if "generate" in stages and not stages["generate"].get("checkpoint") and model_root is not None:
        # older iterations: the generator was the checkpoint in model_iter_<n>
        mdir = Path(model_root) / f"model_iter_{n}"
        for c in (mdir / "best_mol_stab.ckpt", mdir / "run0" / "last.ckpt"):
            if c.is_file():
                stages["generate"]["checkpoint"] = str(c)
                rebuilt.append("checkpoint")
                break
    g, dd, sc = stages.get("generate", {}), stages.get("dedup", {}), stages.get("score_filter", {})
    rg, pc, pf, h5 = stages.get("relax_geo", {}), stages.get("prop_calc", {}), stages.get("prop_filter", {}), stages.get("hdf5", {})
    tr = stages.get("train", {})
    plan = None
    if (iter_dir / "targets.json").exists():
        try:
            plan = json.loads((iter_dir / "targets.json").read_text())
        except (OSError, ValueError):
            plan = None
    n_targets = g.get("n_targets", len(plan["targets"]) if plan else None)
    valid = pf.get("n_valid_qm", pc.get("n_with_qm"))
    hits = pf.get("n_hits")
    added = h5.get("n_added")
    generated = g.get("n_generated")
    row = {
        "iteration": n, "n_targets": n_targets, "requested": g.get("n_requested"), "generated": generated,
        "after_dedup": dd.get("n_out"), "after_score": sc.get("n_out"),
        "after_geometry": rg.get("n_out") if rg.get("ran") else None,
        "valid_qm": valid, "hits": hits, "added": added,
        "hit_rate": (hits / valid) if (hits is not None and valid) else None,
        "yield": (added / generated) if (added is not None and generated) else None,
    }
    # details
    ckpt = g.get("checkpoint")
    model = "–"
    if ckpt:
        p = Path(ckpt)
        model = f"{p.parent.name}/{p.name}" if p.parent.name.startswith("model_iter") else (
            f"{p.parents[1].name}/{p.parent.name}/{p.name}" if len(p.parents) > 1 else p.name)
    status = tr.get("status")
    training = {"trained": f"trained on {', '.join(tr.get('datasets', [])) or 'the dataset'}"
                           + (f" (new data from iterations {tr['new_from_iterations']})"
                              if len(tr.get("new_from_iterations") or []) > 1 else "")
                           + (f" from {tr['fine_tuned_from']}" if tr.get("fine_tuned_from") else ""),
                "reused": f"not retrained: {tr.get('reason', '')}",
                "copied": f"not trained here: copy of {tr.get('reason', '')}"}.get(status, status or "–")
    methods = data.get("methods", {})
    anchor = "–"
    if plan:
        t0 = next((t for t in plan["targets"] if t.get("meta", {}).get("is_anchor") or t["id"] == 0), None)
        if t0:
            anchor = ", ".join(f"{k} {v:g}" for k, v in t0["props"].items())
    notes = []
    if dd.get("duplicate") or dd.get("in_initial"):
        notes.append(f"dedup removed {dd.get('duplicate', 0)} duplicates, {dd.get('in_initial', 0)} in initial data")
    if sc.get("qed_fail") is not None:
        notes.append(f"score filter: {sc.get('qed_fail')} QED fail, {sc.get('sa_fail')} SA fail, "
                     f"{sc.get('unscored')} unscored")
    if rg.get("killed"):
        notes.append(f"{rg['killed']} geometry optimizations killed")
    if pc.get("killed"):
        notes.append(f"{pc['killed']} property calculations killed")
    if pf.get("no_valid_qm"):
        notes.append(f"{pf['no_valid_qm']} without a valid QM result")
    if g.get("skipped_targets"):
        notes.append(f"targets {g['skipped_targets']} skipped (generation budget)")
    if added is not None and added < min_new:
        notes.append(f"**only {added} molecules added (< min_new_molecules = {min_new}): kept for a later training; "
                     f"the next iteration retrains only once the pending molecules reach {min_new}**")
    elif added is None and n < current_iter:
        notes.append("backward step not recorded")
    elif added is None:
        notes.append("in progress")
    if rebuilt:
        notes.append(f"reconstructed from files: {', '.join(rebuilt)}")
    detail = {"iteration": n, "model": model, "training": training, "anchor": anchor,
              "geometry": methods.get("geometry", "not recorded"), "properties": methods.get("properties", "not recorded"),
              "notes": "; ".join(notes) or ""}
    return row, detail


def write_report(cfg, al: dict, data_dir, log=print) -> Optional[Path]:
    """Rebuild results/al_report.md and results/al_summary.csv from all iterations; never raises."""
    try:
        data_dir = Path(data_dir)
        exp_dir = Path(str(cfg.exp_config_path)).parent.parent
        out_dir = exp_dir / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_hdf5 = None
        hdf5_dir = data_dir / "hdf5"
        if hdf5_dir.is_dir():
            outs = sorted(hdf5_dir.glob("*-output.hdf5"))
            output_hdf5 = outs[0] if outs else None
        iters = sorted((int(m.group(1)), p) for p in data_dir.glob("iter_*")
                       if p.is_dir() and (m := re.fullmatch(r"iter_(\d+)", p.name)))
        current = int(cfg.loop.current_iter)
        rows, details = [], []
        for n, p in iters:
            r, d = _iteration_row(p, n, output_hdf5, current, str(cfg.EQdiffParam.model_root),
                                  int(cfg.EQdiffParam.get("min_new_molecules", 6)))
            rows.append(r)
            details.append(d)

        with (out_dir / REPORT_CSV).open("w", newline="") as f:
            keys = [k for k, _ in COLUMNS] + ["model", "training", "anchor", "geometry", "properties", "notes"]
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r, d in zip(rows, details):
                w.writerow({**{k: r[k] for k, _ in COLUMNS}, **{k: d[k] for k in keys if k in d and k != "iteration"}})

        lines = [f"# Active-learning study: {cfg.experiment_name}", "",
                 f"Updated {_now()} · iterations with data: {len(rows)} · next iteration: {current} of "
                 f"{cfg.loop.num_iterations}", "", "## Methods (current configuration)", "",
                 f"- **Generator:** {generator_method(cfg)}",
                 f"- **Target selection:** {selection_method(cfg, al)}",
                 f"- **Geometry optimization:** {geometry_method(cfg)}",
                 f"- **Property calculation:** {property_method(cfg)}"]
        for s in screening_method(cfg, al):
            lines.append(f"- **Screening:** {s}")
        lines += ["", "## Molecules per iteration", "",
                  "| " + " | ".join(h for _, h in COLUMNS) + " |",
                  "|" + "|".join("---:" for _ in COLUMNS) + "|"]
        for r in rows:
            lines.append("| " + " | ".join(_fmt(r[k], pct=k in ("hit_rate", "yield")) for k, _ in COLUMNS) + " |")
        if rows:
            tot = {k: sum(r[k] for r in rows if r[k] is not None) for k in ("generated", "valid_qm", "hits", "added")}
            lines.append(f"| **all** | | | {tot['generated']} | | | | {tot['valid_qm']} | {tot['hits']} | "
                         f"{tot['added']} | {_fmt(tot['hits'] / tot['valid_qm'] if tot['valid_qm'] else None, True)} | "
                         f"{_fmt(tot['added'] / tot['generated'] if tot['generated'] else None, True)} |")
        lines += ["", "Hit rate = pass property filter / valid QM results; yield = added to HDF5 / generated. "
                  "– = stage not run (or not recorded).", "",
                  "## Per-iteration details", "",
                  "| Iter | Generator checkpoint | Training | Anchor target | Geometry | Properties | Notes |",
                  "|---:|---|---|---|---|---|---|"]
        for d in details:
            lines.append(f"| {d['iteration']} | {d['model']} | {d['training']} | {d['anchor']} | {d['geometry']} | "
                         f"{d['properties']} | {d['notes']} |")
        (out_dir / REPORT_MD).write_text("\n".join(lines) + "\n")
        log(f"  Study report updated: {out_dir / REPORT_MD}")
        return out_dir / REPORT_MD
    except Exception as err:   # the report must never stop the pipeline
        log(f"WARNING: could not update the study report ({err!r})")
        return None
