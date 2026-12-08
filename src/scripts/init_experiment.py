"""
src.scripts.init_experiment - Initialize a new experiment with configuration 

This module provides tools to quickly create new experiments with proper directory structure
and configuration templates.

Usage:
    From Python:
        from src.scripts import init_experiment
        init_experiment("my_experiment")
    
    From CLI:
        python init_experiment.py --name my_experiment
        python init_experiment.py my_experiment
        python src/scripts/init_experiment.py --name aqm7x_rand --from-experiment aqm7x_0

With --from-experiment SRC the new experiment starts from SRC's trained iteration-0 model instead of training
one (see clone_from_experiment). Needs only the standard library and PyYAML, so it runs in any environment
when called as a script (python -m src.scripts.init_experiment imports the whole src package and therefore
needs the pipeline environment).
"""

import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

# Settings the copied iteration-0 model depends on; they are taken over from the source experiment.
MODEL_KEYS = ("base_dataset_path", "EQdiffParam.dataset", "EQdiffParam.context_mapping",
              "EQdiffParam.properties_list", "EQdiffParam.split_seed", "EQdiffParam.concat_datasets")


_REF = re.compile(r"\$\{([^${}]*)\}")


def _config_file_module():
    """src/utils/config_file.py, loaded by path so this script does not import the src package."""
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "utils" / "config_file.py"
    spec = importlib.util.spec_from_file_location("qalpa_config_file", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_cfg(path: Path) -> dict:
    import yaml
    with Path(path).open() as f:
        return yaml.safe_load(f)


def _get(cfg: dict, key: str, default=None):
    node = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def _set(cfg: dict, key: str, value) -> None:
    *parents, last = key.split(".")
    node = cfg
    for part in parents:
        node = node.setdefault(part, {})
    node[last] = value


def _resolve(cfg: dict, key: str, base_path: Path) -> str:
    """Value of `key` with ${a.b} references (and ${repo_root:}) resolved, as Hydra/OmegaConf would resolve it.

    References are looked up in the experiment config on top of the framework defaults it pulls in through its
    `defaults:` list (global_config.yaml, src_paths.yaml, eqdiff_model.yaml), e.g. ${paths.data}.
    """
    cf = _config_file_module()
    cfg = cf._merge(cf.framework_defaults(base_path), cfg)

    def sub(match, depth):
        ref = match.group(1).strip()
        if ref.startswith("repo_root:"):
            return str(base_path.resolve())
        value = _get(cfg, ref)
        if value is None:
            raise KeyError(f"Cannot resolve ${{{ref}}} in the experiment config")
        return expand(str(value), depth + 1)

    def expand(text, depth=0):
        if depth > 20:
            raise ValueError(f"Too deeply nested references while resolving {key}")
        prev = None
        while prev != text:
            prev, text = text, _REF.sub(lambda m: sub(m, depth), text)
        return text

    value = _get(cfg, key)
    if value is None:
        raise KeyError(f"{key} is not set in the experiment config")
    return expand(str(value))


def clone_from_experiment(src_name: str, exp_name: str, base_path: Path, exp_configs_dir: Path,
                          exp_jobs_dir: Path, dataset_path=None, verbose: bool = True) -> None:
    """Set up experiment `exp_name` to start from the trained iteration-0 model of experiment `src_name`.

    - experiment_config.yaml: a copy of the source config (so every model-relevant setting matches), with the new
      experiment_name, loop.current_iter: 0, pipeline.start_at: plan (iteration 0 plans/generates with the copied
      model; split and train are not run) and a from_experiment record of where the model came from.
    - the source's trajectory CSV(s), init_exp.yaml and job scripts (paths switched to the new experiment);
    - Data/<new>/diffusion_wdir/model_registry/model_iter_0/: the source checkpoint (best_mol_stab.ckpt, else
      run0/last.ckpt) and its sampling.json;
    - Data/<new>/diffusion_wdir/data/dataset_0/: a copy (not a link: without concat_datasets the forward step
      deletes the dataset files after generation) of the source's dataset_0 split, which later trainings
      concatenate on.
    Edit al.*, filters, num_samples, ... afterwards; keep the MODEL_KEYS settings, or the checkpoint will not fit.
    """
    import yaml
    src_dir = base_path / "Experiments" / src_name
    src_config = src_dir / "configs" / "experiment_config.yaml"
    if not src_config.is_file():
        raise FileNotFoundError(f"Source experiment config not found: {src_config}")
    cfg = _load_cfg(src_config)
    src_model_dir = Path(_resolve(cfg, "EQdiffParam.model_root", base_path)) / "model_iter_0"
    ckpt = next((c for c in (src_model_dir / "best_mol_stab.ckpt", src_model_dir / "run0" / "last.ckpt")
                 if c.is_file()), None)
    if ckpt is None:
        raise FileNotFoundError(f"No trained iteration-0 checkpoint in {src_model_dir}")
    concat = bool(_get(cfg, "EQdiffParam.concat_datasets", False))
    src_dataset0 = Path(_resolve(cfg, "EQdiffParam.dataset_root", base_path)) / "dataset_0"
    if concat and not (src_dataset0 / "raw" / "train_data.pickle").is_file():
        raise FileNotFoundError(f"Source split not found: {src_dataset0}/raw/train_data.pickle")
    src_dataset = _resolve(cfg, "base_dataset_path", base_path)
    if dataset_path is not None and str(dataset_path) != src_dataset:
        raise ValueError(f"--dataset-path {dataset_path} differs from the dataset the source model was trained on "
                         f"({src_dataset}); omit it with --from-experiment")

    # config: the source settings, reset to iteration 0 (interpolations such as ${paths.data} are kept as text)
    cfg["experiment_name"] = exp_name
    if isinstance(cfg.get("experiment"), dict):
        cfg["experiment"]["name"] = exp_name          # descriptive copy of the name (template field)
    _set(cfg, "loop.current_iter", 0)
    _set(cfg, "pipeline.start_at", "plan")
    cfg["from_experiment"] = {"name": src_name, "model": str(ckpt),
                              "dataset_0": str(src_dataset0) if concat else None}
    config_dest = exp_configs_dir / "experiment_config.yaml"
    with config_dest.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
    # a source config that holds the merged framework defaults becomes an experiment-only config again
    _config_file_module().clean_config_file(config_dest, base_path, backup_suffix=None,
                                            log=print if verbose else (lambda *a: None))
    for f in (src_dir / "configs").iterdir():
        if f.is_file() and (f.name.startswith("trajectory_") or f.name == "init_exp.yaml"):
            text = f.read_text()
            if f.suffix in (".yaml", ".yml"):
                text = re.sub(rf"\b{re.escape(src_name)}\b", exp_name, text)
            (exp_configs_dir / f.name).write_text(text)
    for job in ("qalpa_forward.sh", "qalpa_backward.sh"):
        src_job = src_dir / "jobs" / job
        if src_job.is_file():
            (exp_jobs_dir / job).write_text(src_job.read_text().replace(f"Experiments/{src_name}/",
                                                                        f"Experiments/{exp_name}/"))
            (exp_jobs_dir / job).chmod(src_job.stat().st_mode)
    if verbose:
        print(f"  ✓ Config, trajectory and job scripts taken over from {src_name} (iteration 0, start_at: plan)")

    # model and split
    new_cfg = _load_cfg(config_dest)
    model_dir = Path(_resolve(new_cfg, "EQdiffParam.model_root", base_path)) / "model_iter_0"
    dst = model_dir / ckpt.relative_to(src_model_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt, dst)
    if (src_model_dir / "sampling.json").is_file():
        shutil.copy2(src_model_dir / "sampling.json", model_dir / "sampling.json")
    (model_dir / "FROM_EXPERIMENT.txt").write_text(f"copied from {ckpt}\n")
    if verbose:
        print(f"  ✓ Copied the iteration-0 model {ckpt} -> {dst}")
    if concat:
        dst0 = Path(_resolve(new_cfg, "EQdiffParam.dataset_root", base_path)) / "dataset_0"
        if verbose:
            print(f"  ... copying the dataset_0 split ({src_dataset0}), this can take a few minutes")
        shutil.copytree(src_dataset0, dst0)
        if verbose:
            print(f"  ✓ Copied dataset_0 -> {dst0}")

    # bookkeeping for the study report (same format as src.utils.al_report.update_stage, written directly so
    # this script does not import the src package): iteration 0 did not train, its model is a copy
    iter0 = Path(_resolve(new_cfg, "data.exp_data_path", base_path)) / "iter_0"
    iter0.mkdir(parents=True, exist_ok=True)
    summary = {"iteration": 0, "stages": {"train": {
        "status": "copied", "source": str(ckpt), "reason": f"model_iter_0 of {src_name}",
        "time": datetime.now().isoformat(timespec="seconds")}}}
    (iter0 / "iteration_summary.json").write_text(json.dumps(summary, indent=2))


def init_experiment(exp_name: str, dataset_path: str = None, base_path: str = None, verbose: bool = True,
                    from_experiment: str = None):
    """
    Initialize a new experiment with directory structure and configuration template.
    
    Creates:
    - Experiments/{exp_name}/configs/experiment_config.yaml
    - Experiments/{exp_name}/jobs/
    - Experiments/{exp_name}/results/
    - Experiments/{exp_name}/logs/
    - Data/{exp_name}/ (for experiment-specific data)
    
    Args:
        exp_name: Name of the experiment
        dataset_path: Path to the dataset to be used for the experiment (taken from the source with from_experiment)
        base_path: Base path to project root (default: auto-detected from script location)
        verbose: Print status messages (default: True)
        from_experiment: Name of an existing experiment (e.g. "aqm7x_0") whose trained iteration-0 model, split and
            settings the new experiment starts from (see clone_from_experiment)
    
    Raises:
        FileExistsError: If experiment already exists
        FileNotFoundError: If template config not found
        FileNotFoundError: If template job scripts not found
        FileNotFoundError: If dataset path does not exist
    """
    
    # Auto-detect project root if not provided
    if base_path is None:
        # Get project root (2 levels up from this script)
        script_dir = Path(__file__).parent
        base_path = script_dir.parent.parent
    
    base_path = Path(base_path)
    
    # Define paths
    experiments_dir = base_path / "Experiments"
    
    # Check if experiment already exists
    v = 0
    while (experiments_dir / f"{exp_name}_{v}").exists():
        v += 1
    exp_name = f"{exp_name}_{v}"                # Append version number to experiment name
    exp_data_dir = base_path / "Data" / exp_name   # data.exp_data_path = ${paths.data}/${experiment_name}
    exp_dir = experiments_dir / exp_name
    exp_jobs_dir = exp_dir / "jobs"
    exp_configs_dir = exp_dir / "configs"

    template_config = experiments_dir / "templates" / "configs" / "experiment_config.yaml"
    template_forward_job = experiments_dir / "templates" / "jobs" / "qalpa_forward.sh"
    template_backward_job = experiments_dir / "templates" / "jobs" / "qalpa_backward.sh"
    # Check if template exists
    if not template_config.exists():
        raise FileNotFoundError(f"Template config not found at {template_config}")
    if not template_forward_job.exists():
        raise FileNotFoundError(f"Template forward job script not found at {template_forward_job}")
    if not template_backward_job.exists():
        raise FileNotFoundError(f"Template backward job script not found at {template_backward_job}")
    if from_experiment is None:
        if dataset_path is None:
            raise ValueError("dataset_path is required (unless from_experiment is given)")
        if not Path(dataset_path).exists():
            raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")
    elif not (experiments_dir / from_experiment / "configs" / "experiment_config.yaml").is_file():
        raise FileNotFoundError(f"Source experiment not found: {experiments_dir / from_experiment}")
    
    # Create directories
    if verbose:
        print(f"Creating experiment: {exp_name}")
    
    exp_dir.mkdir(parents=True, exist_ok=False)
    exp_configs_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "results").mkdir(parents=True, exist_ok=True)
    (exp_dir / "logs").mkdir(parents=True, exist_ok=True)
    (exp_dir / "jobs").mkdir(parents=True, exist_ok=True)
    exp_data_dir.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"  ✓ Created directory structure at {exp_dir}")
    
    if from_experiment is not None:
        try:
            clone_from_experiment(from_experiment, exp_name, base_path, exp_configs_dir, exp_jobs_dir,
                                  dataset_path=dataset_path, verbose=verbose)
        except Exception:
            # leave nothing half-made behind
            shutil.rmtree(exp_dir, ignore_errors=True)
            shutil.rmtree(exp_data_dir, ignore_errors=True)
            raise
        if verbose:
            print(f"\n✓ Experiment '{exp_name}' initialized from {from_experiment}!")
            print("\nNext steps:")
            print(f"  1. Edit {exp_configs_dir / 'experiment_config.yaml'}: al.*, filters, num_samples, ... "
                  f"(keep {', '.join(MODEL_KEYS)})")
            print(f"  2. submit {exp_jobs_dir / 'qalpa_forward.sh'} (iteration 0 starts at plan with the copied model)")
            print(f"     then {exp_jobs_dir / 'qalpa_backward.sh'}")
        return exp_name

    # Copy template config
    config_dest = exp_configs_dir / "experiment_config.yaml"
    shutil.copy2(template_config, config_dest)
    # Copy template job scripts
    shutil.copy2(template_forward_job, exp_jobs_dir / "qalpa_forward.sh")
    shutil.copy2(template_backward_job, exp_jobs_dir / "qalpa_backward.sh")
    
    if verbose:
        print(f"  ✓ Copied config template to {config_dest}")
        print(f"  ✓ Copied job script templates to {exp_jobs_dir}")
    
    # Read and customize the config
    config_content = config_dest.read_text()
    
    # Absolute paths injected into the config and job scripts
    repo_root_abs = str(base_path.resolve())
    exp_config_dir_abs = str(exp_configs_dir.resolve())

    # Replace experiment name in the config
    config_content = config_content.replace("template_experiment", exp_name)
    config_content = config_content.replace("template_dataset", str(dataset_path))
    # Inject the repo root so Hydra can resolve the absolute defaults (searchpath)
    config_content = config_content.replace("@@REPO_ROOT@@", repo_root_abs)
    config_dest.write_text(config_content)


    # Customize the copied job scripts with absolute repo root and experiment config dir
    exp_jobs_dir_abs = str(exp_jobs_dir.resolve())
    for job_script in (exp_jobs_dir / "qalpa_forward.sh", exp_jobs_dir / "qalpa_backward.sh"):
        job_content = job_script.read_text()
        job_content = job_content.replace("@@REPO_ROOT@@", repo_root_abs)
        job_content = job_content.replace("@@EXP_CONFIG_DIR@@", exp_config_dir_abs)
        job_content = job_content.replace("@@JOB_DIR@@", exp_jobs_dir_abs)
        job_script.write_text(job_content)
    
    if verbose:
        print(f"  ✓ Wired job scripts to config dir: {exp_config_dir_abs}")
    
    if verbose:
        print(f"\n✓ Experiment '{exp_name}' initialized successfully!")
        print(f"\nNext steps:")
        print(f"  1. Edit config: {config_dest}")
        print(f"     - Set base_dataset_path to your dataset")
        print(f"     - Customize data.props and data.scores if needed")
        print(f"     - Adjust training/geometry/properties as needed")
        print(f"\n  2. Run experiment: Alternatively")
        print(f"     - submit  {exp_jobs_dir / 'qalpa_forward.sh'}")
        print(f"     - submit  {exp_jobs_dir / 'qalpa_backward.sh'}")
    return exp_name

    


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Initialize a new experiment with configuration scaffolding",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python init_experiment.py my_experiment
  python init_experiment.py --name my_experiment --dataset-path /path/to/dataset
  python init_experiment.py --name my_experiment --dataset-path /path/to/dataset --base-path /path/to/root
  python src/scripts/init_experiment.py --name aqm7x_rand --from-experiment aqm7x_0
        """
    )
    
    parser.add_argument(
        "name",
        nargs="?",
        help="Name of the experiment to create"
    )
    parser.add_argument(
        "--name",
        dest="exp_name",
        help="Name of the experiment to create (alternative to positional argument)"
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=None,
        help="Path to the dataset to be used for the experiment (required unless --from-experiment is given)"
    )
    parser.add_argument(
        "--from-experiment",
        default=None,
        help="Existing experiment (e.g. aqm7x_0) whose trained iteration-0 model, dataset_0 split and settings "
             "the new experiment starts from; iteration 0 then begins at 'plan' without retraining"
    )
    parser.add_argument(
        "--base-path",
        type=Path,
        help="Base path to project root (auto-detected if not provided)"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress output messages"
    )
    
    args = parser.parse_args()
    
    # Get experiment name from positional or named argument
    exp_name = args.name or args.exp_name
    
    if not exp_name:
        parser.print_help()
        print("\nError: experiment name is required")
        exit(1)
    
    try:
        init_experiment(
            exp_name=exp_name,
            dataset_path=str(args.dataset_path) if args.dataset_path is not None else None,
            base_path=args.base_path,
            verbose=not args.quiet,
            from_experiment=args.from_experiment,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        exit(1)
