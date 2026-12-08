import os
import time
from pathlib import Path
import shutil
import subprocess
from hydra import main as hydra_main
from omegaconf import DictConfig, ListConfig, OmegaConf

from src.utils.data_manage import DataManager
from src.utils.trajectory import Trajectory, read_targets
from src.utils.al_config import al_paths, get_al_cfg, resolve_blocks, resolve_start, validate_al_cfg
from src.utils.candidates import candidate_name, write_candidates_meta
from src.utils.al_report import (REUSED_MARKER, clear_stages, count_xyz, molecules_added, pending_iterations,
                                 record_methods, update_stage, write_report)


# Allow experiment_config.yaml to derive values such as num_context_features from list lengths
OmegaConf.register_new_resolver("len", len, replace=True)

# Resolve the repository root based on this file's location so that paths in
# global_config.yaml work regardless of the current working directory.
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
OmegaConf.register_new_resolver("repo_root", lambda: _REPO_ROOT, replace=True)

# Capture the original working directory before Hydra changes it
_ORIGINAL_CWD = os.getcwd()


def n_nodes_fallback(cfg: DictConfig, n: int, target: list) -> list:
    """Prepend --num-nodes from EQdiffParam.n_nodes when the target has none (unset = sampled atom counts)."""
    if "--num-nodes" in target:
        return target
    n_nodes_cfg = cfg.EQdiffParam.get("n_nodes")
    if isinstance(n_nodes_cfg, (list, ListConfig)):
        n_nodes_cfg = n_nodes_cfg[n] if len(n_nodes_cfg) > 1 else n_nodes_cfg[0]
    if n_nodes_cfg is not None:
        return ["--num-nodes", str(int(n_nodes_cfg)), *target]
    return target


def merge_iteration_hdf5(sources: list, out_path: Path) -> Path:
    """Copy the G-active-loop-<k> groups of several per-iteration HDF5 files into one file (input of the split)."""
    import h5py
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as out:
        for src in sources:
            with h5py.File(src, "r") as h5:
                for name in h5:
                    if name in out:
                        raise ValueError(f"Group {name} occurs in more than one of {sources}")
                    h5.copy(h5[name], out, name=name)
    return out_path


def sync_mlflow(cfg: DictConfig) -> None:
    """Import the TensorBoard logs of all iterations into MLflow (optional).

    Runs src/scripts/sync_mlflow.py with the separate MLflow environment
    (mlflow.python) so the training env stays untouched. Failures only warn.
    """
    mlcfg = cfg.get("mlflow")
    if not mlcfg or not mlcfg.get("enabled", False):
        return
    cmd = [
        str(mlcfg.python),
        str(Path(_REPO_ROOT) / "src" / "scripts" / "sync_mlflow.py"),
        "--model-root", str(cfg.EQdiffParam.model_root),
        "--tracking-uri", str(mlcfg.tracking_uri),
        "--experiment", str(cfg.experiment_name),
    ]
    try:
        subprocess.run(cmd, check=True, cwd=_ORIGINAL_CWD)
    except (subprocess.CalledProcessError, OSError) as err:
        print(f"WARNING: MLflow sync failed ({err}); training results are unaffected.")


@hydra_main(version_base=None, config_path="../../configs", config_name="experiment_config")
def main(cfg: DictConfig):
    '''
    Main function to run the workflow.
    It sets up the environment, runs pipeline units in a loop.
    Configuration is provided by Hydra/OmegaConf (experiment_config.yaml and its imports).
    '''
    # Setup environment for GNN
    gpus_per_task = int(os.environ.get("SLURM_GPUS_ON_NODE", 1))
    cpus_per_task = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

    # Create the intial hdf5 data directory if it doesn't exist (experiment_config.yaml -> data.exp_data_path)
    dm = DataManager(cfg.base_dataset_path, cfg.data.exp_data_path)
    dm.hdf5_appending_flag = bool(cfg.hdf5.appending_flag)
    dm.hdf5_iter_flag = bool(cfg.hdf5.hdf5_iter_flag)
    dm.extra_properties_flag = bool(cfg.hdf5.extra_properties_flag)
    dm.initialize_data_directory()

    # Create exterapolating trajectory for properties and scores (experiment_config.yaml -> query.*)
    prop_names = list(cfg.query.props)
    from src.pipeline_blocks.score_screen import trajectory_score_names
    score_names = trajectory_score_names(cfg)   # none if query.score_reference: initial_mean
    my_trajectory = Trajectory(cfg.query.trajectory_csv, prop_names=prop_names, score_names=score_names,
                               use_num_nodes=bool(cfg.query.get("fix_num_nodes", True)))

    # Optional active-learning target planning (experiment_config.yaml -> al.*, defaults in src/configs/al.yaml)
    al = get_al_cfg(cfg)
    al_on = bool(al["enabled"])
    validate_al_cfg(cfg, al, my_trajectory)

    # Current active-learning iteration and loop settings (experiment_config.yaml -> loop.* / EQdiffParam.*)
    n = cfg.loop.current_iter
    
    if n > cfg.loop.num_iterations:
        raise ValueError(f"Current iteration {n} exceeds the total number of iterations {cfg.loop.num_iterations}.")

    # Pipeline blocks and optional resume point (eqmgen_paths.yaml -> pipeline.blocks / pipeline.start_at)
    pipeline_blocks = resolve_blocks(cfg, al)
    start_at = resolve_start(cfg, al, pipeline_blocks)
    if start_at in pipeline_blocks:
        active_blocks = set(pipeline_blocks[pipeline_blocks.index(start_at):])
    else:
        active_blocks = set(pipeline_blocks)

    print(f"\n Iteration {n}")

    # Create directories for the current iteration
    dm.create_iteration_directories(n)
    
    # Determine checkpoint to load from
    pervious_model_path = Path(cfg.EQdiffParam.model_root) / f"model_iter_{n - 1}"
    pervious_best_ckpt = pervious_model_path / "best_mol_stab.ckpt"
    pervious_last_ckpt = pervious_model_path / "run0" / "last.ckpt"
    if n > 0:
        load_ckpt = pervious_best_ckpt if pervious_best_ckpt.exists() else pervious_last_ckpt
    elif cfg.EQdiffParam.load_ckpt_from_pretrained not in (None, "None", ""):
        load_ckpt = cfg.EQdiffParam.load_ckpt_from_pretrained
    else:
        load_ckpt = None
    # Prepare current iteration's model directory
    itr_model_path = Path(cfg.EQdiffParam.model_root) / f"model_iter_{n}"
    itr_model_path.mkdir(parents=True, exist_ok=True)
    iter_best_ckpt = itr_model_path  / "best_mol_stab.ckpt"
    iter_last_ckpt = itr_model_path / "run0" / "last.ckpt"
    save_ckpt = iter_best_ckpt if iter_best_ckpt.exists() else iter_last_ckpt  

    # Per-iteration bookkeeping for the study report (results/al_report.md): forget the stages about to rerun
    clear_stages(dm.current_data, active_blocks)
    record_methods(dm.current_data, n, cfg, al)

    # Too few new molecules for a meaningful retraining (EQdiffParam.min_new_molecules, default 6): skip split and
    # train and reuse the model of iteration n-1. The molecules are not lost: they stay pending, and the next
    # training builds its dataset from every iteration since the last real training.
    min_new = int(cfg.EQdiffParam.get("min_new_molecules", 6))
    pending = pending_iterations(cfg.EQdiffParam.model_root, n) if n > 0 else []
    added = [molecules_added(dm.data_directory, k, dm.output_hdf5) for k in pending]
    n_new = sum(a for a in added if a is not None)
    # unknown counts (backward step not recorded) never trigger a skip
    reuse_model = bool(pending) and None not in added and n_new < min_new
    if reuse_model:
        print(f"  Only {n_new} new molecules from iterations {pending} (< min_new_molecules = {min_new}): skipping "
              f"split and training, reusing model_iter_{n - 1}; they are kept for the next training.")
        stale = Path(cfg.EQdiffParam.dataset_root) / f"dataset_{n}"
        if cfg.EQdiffParam.concat_datasets and stale.exists():
            # a dataset_n from an earlier attempt would otherwise be trained on later (and duplicate its molecules)
            moved = stale.with_name(f"dataset_{n}.skipped")
            if moved.exists():
                shutil.rmtree(moved)
            stale.rename(moved)
            print(f"  Moved the existing {stale.name} aside to {moved.name}")

    # Step 1: Run data split
    if 'split' in active_blocks and reuse_model:
        print(f"  Data split skipped (dataset_{n} is not created)")
    elif 'split' in active_blocks:
        print(f" Running Data split, concatenation is: {cfg.EQdiffParam.concat_datasets} ")
        if cfg.EQdiffParam.concat_datasets:
            # dataset_0 <- base HDF5, dataset_n <- molecules labelled in iteration n-1
            # (per-iteration HDF5, written only when hdf5.hdf5_iter_flag is True)
            if n > 0 and not cfg.hdf5.hdf5_iter_flag:
                raise ValueError("EQdiffParam.concat_datasets requires hdf5.hdf5_iter_flag: True")
            source_root = (Path(cfg.EQdiffParam.dataset_root) / f"dataset_{n}")
            if n == 0:
                source = dm.input_hdf5
            else:
                # molecules of iteration n-1, plus those of earlier iterations whose training was skipped
                sources = [dm.data_directory / f"iter_{k}" / "hdf5" / "output.hdf5" for k in pending]
                for src in sources:
                    if not src.is_file():
                        raise FileNotFoundError(f"Source HDF5 for dataset_{n} not found: {src}. Did that backward step finish?")
                source = sources[0] if len(sources) == 1 else dm.current_data / "hdf5" / "training_input.hdf5"
                if len(sources) > 1 and not (source_root / "raw" / "train_data.pickle").is_file():
                    merge_iteration_hdf5(sources, source)
                    print(f"  dataset_{n} combines the molecules of iterations {pending} ({n_new} molecules)")
        else:
            source = dm.output_hdf5 if cfg.hdf5.appending_flag else dm.input_hdf5
            source_root = Path(cfg.EQdiffParam.dataset_root)
        if not (source_root / "raw" / "train_data.pickle").is_file():
            source_root.mkdir(parents=True, exist_ok=True)
            print(f"  Running Data split, source: {source}, target: {source_root}")
            cmd = [
                "srun",
                "--ntasks=1",
                f"--cpus-per-task={cpus_per_task}",
                f"--gres=gpu:{gpus_per_task}",
                "--exclusive",
                "--export=ALL",
                "python",
                str(Path(cfg.EQdiff.split)),
                "--file-path",
                str(source),
                "--out-path",
                str(source_root),
                "--seed",
                str(cfg.EQdiffParam.get("split_seed", 42)),
                "--min-holdout",
                str(cfg.EQdiffParam.get("min_holdout", 4)),
            ]
            subprocess.run(
                cmd, check=True, cwd=_ORIGINAL_CWD, env=os.environ.copy()
            )

    # step 2: Diffusion model training
    if reuse_model and ('train' in active_blocks or not save_ckpt.exists()):
        if load_ckpt is None or not Path(load_ckpt).is_file():
            raise FileNotFoundError(f"Cannot reuse the model of iteration {n - 1}: no checkpoint at {load_ckpt}")
        # keep the file layout (best_mol_stab.ckpt or run0/last.ckpt) so the next iteration finds it the same way
        dst = iter_best_ckpt if Path(load_ckpt).name == iter_best_ckpt.name else iter_last_ckpt
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(load_ckpt, dst)
        reason = (f"only {n_new} new molecules from iterations {pending} (< min_new_molecules = {min_new}); "
                  f"copied {load_ckpt}")
        (itr_model_path / REUSED_MARKER).write_text(reason + "\n")
        print(f"  Training skipped: {reason} -> {dst}")
        update_stage(dm.current_data, n, "train", status="reused", source=str(load_ckpt),
                     reason=f"only {n_new} new molecules from iterations {pending} (< {min_new}); "
                            f"copy of {Path(load_ckpt).parent.name}")
    elif 'train' in active_blocks:
        (itr_model_path / REUSED_MARKER).unlink(missing_ok=True)   # trained now, whatever an earlier attempt did
        print("  Running Diffusion model training ")
        if cfg.EQdiffParam.concat_datasets:
            # Training on datasets 0..n requires dataset_n (from the split block)
            expected = Path(cfg.EQdiffParam.dataset_root) / f"dataset_{n}" / "raw" / "train_data.pickle"
            if not expected.is_file():
                raise FileNotFoundError(
                    f"{expected} not found. Run the 'split' block for iteration {n} "
                    "(pipeline.start_at: split) before training."
                )
        cmd = ["srun", "--ntasks=1", f"--cpus-per-task={cpus_per_task}", f"--gres=gpu:{gpus_per_task}",
            "--exclusive", "--export=ALL",
            "python", str(cfg.EQdiff.train),
            "--conf", str(Path(cfg.code_paths.configs) / "eqdiff_model.yaml"),
            "--save-dir", str(itr_model_path),
            "--dataset", str(cfg.EQdiffParam.dataset),
            "--dataset-root", str(Path(cfg.EQdiffParam.dataset_root)),
            "--gpus", str(gpus_per_task),
            "--batch-size", str(cfg.EQdiffParam.batch_size_tr),
            "--num-epochs", str(cfg.EQdiffParam.num_epochs),
            "--test-interval", str(cfg.EQdiffParam.test_interval),
            ]
        if load_ckpt is not None:
            cmd += ["--load-ckpt-from-pretrained", str(load_ckpt)]
        # Property conditioning (EQdiffParam.context_mapping / properties_list); without these
        # run_train.py falls back to its defaults (context_mapping=False, properties_list=[]).
        if cfg.EQdiffParam.get("context_mapping", False):
            props = list(cfg.EQdiffParam.get("properties_list") or [])
            if not props:
                raise ValueError("EQdiffParam.context_mapping is true but EQdiffParam.properties_list is empty.")
            cmd += ["--context-mapping",
                    "--num-context-features", str(len(props)),
                    "--properties-list", *map(str, props)]
        if cfg.EQdiffParam.concat_datasets:
            cmd += ["--concat-datasets",
                    "--alpha", str(cfg.EQdiffParam.alpha),
                    "--beta", str(cfg.EQdiffParam.beta)]
            if cfg.EQdiffParam.get("samples_per_epoch") is not None:
                cmd += ["--samples-per-epoch", str(cfg.EQdiffParam.samples_per_epoch)]
            if cfg.EQdiffParam.get("min_original_share") is not None:
                cmd += ["--min-original-share", str(cfg.EQdiffParam.min_original_share)]
            if cfg.EQdiffParam.get("max_draws_per_sample") is not None:
                cmd += ["--max-draws-per-sample", str(cfg.EQdiffParam.max_draws_per_sample)]
        result = subprocess.run(cmd, check=True, cwd=_ORIGINAL_CWD, env=os.environ.copy())
        sync_mlflow(cfg)
        root = Path(cfg.EQdiffParam.dataset_root)
        datasets = (sorted((p.name for p in root.glob("dataset_*") if (p / "raw" / "train_data.pickle").is_file()),
                           key=lambda s: int(s.split("_")[1]) if s.split("_")[1].isdigit() else 0)
                    if cfg.EQdiffParam.concat_datasets else [root.name])
        update_stage(dm.current_data, n, "train", status="trained", datasets=datasets, new_from_iterations=pending,
                     fine_tuned_from=(Path(load_ckpt).parent.name if n > 0 else str(load_ckpt)) if load_ckpt else None)
    # Re-check after training: best_mol_stab.ckpt may only exist now
    save_ckpt = iter_best_ckpt if iter_best_ckpt.exists() else iter_last_ckpt
    if not save_ckpt.exists():
        raise FileNotFoundError(f"Expected model checkpoint not found at {save_ckpt}. Check training logs for errors.")

    # Step 2b (active learning): choose this iteration's targets from the labelled data and the generator's past
    # accuracy. It does not depend on split/train, so it runs right before generation; re-planning (delete
    # targets.json, pipeline.start_at: plan) then does not retrain the model.
    if al_on and 'plan' in active_blocks:
        print(f"  Running Plan targets ({al['query_strategy']}) ")
        from src.pipeline_blocks.plan_targets import run_plan
        run_plan(traj=my_trajectory, al=al, hdf5_path=dm.output_hdf5, iter_dir=dm.current_data, iteration=n,
                 total_samples=int(cfg.EQdiffParam.num_samples), seed=int(cfg.system.seed),
                 state_file=al_paths(cfg)["state_file"], reference_hdf5=dm.input_hdf5)

    # Step 3: Generate molecules
    generated_data_path = dm.current_data / "generated"
    if 'generate' in active_blocks and al_on:
        print("  Running Generate molecules for the planned targets  ")
        plan = read_targets(dm.current_data)
        if plan is None:
            raise FileNotFoundError(f"No targets.json in {dm.current_data}; include the 'plan' block before 'generate'.")
        dm.clean_dir(dm.query_data)
        # with dedup, query/ is filled by the dedup block with the surviving molecules only
        fill_query = 'dedup' not in active_blocks
        cand_meta = {}
        started = time.time()
        done, per_target = [], {}
        for t in plan[1]:
            if cand_meta and (time.time() - started) > float(al["generation_budget_hours"]) * 3600:
                print(f"  Generation budget reached; skipping targets from {t.id} on.")
                break
            done.append(t)
            target_dir = generated_data_path / f"t{t.id}"
            # a rerun overwrites mol_<k>.xyz by index; clear the folder so no files from an earlier run remain
            if target_dir.exists():
                shutil.rmtree(target_dir)
            target = n_nodes_fallback(cfg, n, my_trajectory.target_args(t.props))
            print(f"  Target {t.id}: {' '.join(target)} x {t.n_samples}")
            cmd = ["srun", "--ntasks=1", f"--cpus-per-task={cpus_per_task}", f"--gres=gpu:{gpus_per_task}",
                    "--exclusive", "--export=ALL",
                    "python", str(cfg.EQdiff.generate),
                    "--model-path", str(save_ckpt),
                    "--save-dir", str(target_dir),
                    "--save-xyz",
                    "--batch-size", str(cfg.EQdiffParam.batch_size),
                    "--ngraphs", str(t.n_samples),
                    "--generate-ngraphs-valid",
                    *target,
                    ]
            subprocess.run(cmd, check=True, cwd=_ORIGINAL_CWD, env=os.environ.copy())
            # query/t<id>_mol_<k>.xyz; candidates_meta.json maps each name back to its target
            for xyz in sorted(target_dir.glob("mol_*.xyz")):
                name = candidate_name(t.id, xyz.stem)
                if fill_query:
                    shutil.copy(xyz, dm.query_data / f"{name}.xyz")
                cand_meta[name] = {"target_id": t.id}
            per_target[str(t.id)] = {"requested": int(t.n_samples),
                                     "generated": len(list(target_dir.glob("mol_*.xyz")))}
        write_candidates_meta(dm.current_data, cand_meta)
        update_stage(dm.current_data, n, "generate", checkpoint=str(save_ckpt), n_targets=len(done),
                     n_requested=sum(int(t.n_samples) for t in done), n_generated=len(cand_meta),
                     per_target=per_target, skipped_targets=[t.id for t in plan[1][len(done):]])
        if not cfg.EQdiffParam.concat_datasets:
            dm.clean_dir(dm.diffusion_data_dir / 'raw')
            dm.clean_dir(dm.diffusion_data_dir / 'processed')
    elif 'generate' in active_blocks:
        print("  Running Generate molecules  ")
        # Find Target for the current iteration
        # --num-nodes comes from the trajectory's atNUM column (if present),
        # --fixed-context from the conditioning properties (query.props).
        target = my_trajectory.get_target(n) if (my_trajectory.has_properties or my_trajectory.has_num_nodes) else []
        # fall back to EQdiffParam.n_nodes; if unset, atom counts are sampled from the training distribution
        target = n_nodes_fallback(cfg, n, target)
        print(f"  Generation target: {' '.join(target) if target else '(unconditioned, sampled atom counts)'}")

        cmd = ["srun", "--ntasks=1", f"--cpus-per-task={cpus_per_task}", f"--gres=gpu:{gpus_per_task}",
                "--exclusive", "--export=ALL",
                "python", str(cfg.EQdiff.generate),
                "--model-path", str(save_ckpt),
                "--save-dir", str(generated_data_path),
                "--save-xyz",
                "--batch-size", str(cfg.EQdiffParam.batch_size),
                "--ngraphs", str(cfg.EQdiffParam.num_samples),
                "--generate-ngraphs-valid",
                *target,
                ]
        result = subprocess.run(cmd, check=True, cwd=_ORIGINAL_CWD, env=os.environ.copy())
        update_stage(dm.current_data, n, "generate", checkpoint=str(save_ckpt), n_targets=1,
                     n_requested=int(cfg.EQdiffParam.num_samples),
                     n_generated=len(list(generated_data_path.glob("mol_*.xyz"))))
        # clean temp .ckpt files
        # dm.clean_dir(itr_model_path / "run0", ".ckpt")
        if not cfg.EQdiffParam.concat_datasets:
            dm.clean_dir(dm.diffusion_data_dir / 'raw')
            dm.clean_dir(dm.diffusion_data_dir / 'processed')
        # clean temp generated files .pickle
        shutil.copytree(generated_data_path, dm.query_data, dirs_exist_ok=True)
        # delete all files except .xyz
        dm.clean_dir(dm.query_data, exclude_suffix='.xyz')

    # Step 3b: remove molecules with duplicate connectivity, and those in the initial dataset (al.dedup.enabled,
    # with or without active learning). With AL it reads every molecule from generated/t<id>/ (via
    # candidates_meta.json); without AL, the molecules in query/. Only the survivors are written to query/,
    # which the backward step then works on.
    if 'dedup' in active_blocks:
        print("  Running Dedup (connectivity)  ")
        from src.pipeline_blocks.dedup_molecules import run_dedup
        d = al["dedup"]
        counts = run_dedup(query_dir=dm.query_data, iter_dir=dm.current_data, reference_hdf5=dm.input_hdf5,
                           scope=d.get("scope", "all"), against_initial=bool(d.get("against_initial", True)),
                           cov_factor=float(d.get("cov_factor", 1.3)))
        update_stage(dm.current_data, n, "dedup", n_in=sum(counts.values()), n_out=count_xyz(dm.query_data),
                     duplicate=counts.get("duplicate", 0), in_initial=counts.get("in_initial", 0))

    write_report(cfg, al, dm.data_directory)


if __name__ == "__main__":
    '''
    Main entry point for the script.
    '''
    main()
 
