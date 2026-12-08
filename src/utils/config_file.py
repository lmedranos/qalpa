"""Read and update experiment_config.yaml without writing the merged Hydra defaults into it.

The experiment config only holds the experiment settings; the framework defaults (global_config.yaml,
src/configs/src_paths.yaml, src/configs/eqdiff_model.yaml) are pulled in through its `defaults:` list.
Saving the composed config (OmegaConf.save(cfg)) would copy every default into the file, where duplicates
such as a top-level `concat_datasets: false` next to `EQdiffParam.concat_datasets: true` are misleading.

- update_config_file: change a few `section.key` values in place (text edit, so comments and layout stay).
- clean_config_file: turn a config that already contains the merged defaults back into an experiment-only config
  (restores `defaults:` and the Hydra search path; drops default keys whose value equals the default; keeps a
  default key with a different value as an override, so the composed config does not change).

Only the standard library and PyYAML are used, so init_experiment.py can load this file in any environment.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

DEFAULTS_LIST = ["/global_config", "/src/configs/src_paths@_global_", "/src/configs/eqdiff_model@_global_"]
DEFAULT_FILES = ["global_config.yaml", "src/configs/src_paths.yaml", "src/configs/eqdiff_model.yaml"]
TEMPLATE = "Experiments/templates/configs/experiment_config.yaml"


def _yaml():
    import yaml
    return yaml


def _scalar(value) -> str:
    """YAML text of a scalar value."""
    text = _yaml().safe_dump(value, default_flow_style=True)   # e.g. "6\n...\n" for a plain scalar
    if text.endswith("...\n"):
        text = text[: -len("...\n")]
    return text.strip()


def update_config_file(path, updates: dict) -> None:
    """Set `section.key` (two levels) or top-level `key` values in a YAML file, editing only those lines.

    Falls back to rewriting the file with PyYAML (comments are lost, values kept) if a key is not found as a
    plain `key: value` line.
    """
    path = Path(path)
    lines = path.read_text().splitlines(keepends=True)
    missing = {}
    for dotted, value in updates.items():
        parts = dotted.split(".")
        if len(parts) > 2:
            missing[dotted] = value
            continue
        section, key = (None, parts[0]) if len(parts) == 1 else parts
        in_section, done = section is None, False
        for i, line in enumerate(lines):
            if section is not None:
                if re.match(rf"^{re.escape(section)}:\s*(#.*)?$", line):
                    in_section = True
                    continue
                if in_section and re.match(r"^\S", line):      # next top-level key: section ended
                    break
            if not in_section:
                continue
            indent = "" if section is None else r"[ ]+"
            m = re.match(rf"^({indent}){re.escape(key)}:(\s*)([^#\n]*?)(\s*#.*)?(\r?\n)?$", line)
            if m and (section is not None or not line[:1].isspace()):
                lines[i] = f"{m.group(1)}{key}:{m.group(2) or ' '}{_scalar(value)}{m.group(4) or ''}{m.group(5) or ''}"
                done = True
                break
        if not done:
            missing[dotted] = value
    if missing:
        yaml = _yaml()
        data = yaml.safe_load("".join(lines)) or {}
        for dotted, value in missing.items():
            node = data
            *parents, last = dotted.split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[last] = value
        path.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=False))
        return
    path.write_text("".join(lines))


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def framework_defaults(repo_root) -> dict:
    """The merged default files, in Hydra order (later files override earlier ones)."""
    yaml = _yaml()
    merged = {}
    for rel in DEFAULT_FILES:
        f = Path(repo_root) / rel
        if f.is_file():
            merged = _merge(merged, yaml.safe_load(f.read_text()) or {})
    return merged


def template_keys(repo_root) -> set:
    f = Path(repo_root) / TEMPLATE
    data = _yaml().safe_load(f.read_text()) if f.is_file() else {}
    return set(data or {}) - {"defaults", "hydra"}


def _subtract(saved, default):
    """`saved` without the parts equal to `default` (None if nothing remains)."""
    if isinstance(saved, dict) and isinstance(default, dict):
        out = {}
        for k, v in saved.items():
            if k in default:
                rest = _subtract(v, default[k])
                if rest is not None:
                    out[k] = rest
            else:
                out[k] = v
        return out or None
    return None if saved == default else saved


def experiment_settings(saved: dict, repo_root) -> tuple:
    """(experiment-only config, dropped default keys, kept overrides) for a config holding merged defaults."""
    defaults = framework_defaults(repo_root)
    tkeys = template_keys(repo_root)
    clean = {"defaults": list(saved.get("defaults") or DEFAULTS_LIST),
             "hydra": saved.get("hydra") or {"searchpath": [f"file://{Path(repo_root).resolve()}"]}}
    dropped, overrides = [], []
    for k, v in saved.items():
        if k in ("defaults", "hydra"):
            continue
        if k in tkeys or k not in defaults:
            clean[k] = v                                   # experiment setting (or user-added key)
            continue
        rest = _subtract(v, defaults[k])
        if rest is None:
            dropped.append(k)
        else:
            clean[k] = rest
            overrides.append(k)
    return clean, dropped, overrides


def clean_config_file(path, repo_root, backup_suffix=".bak_merged", log=print) -> dict:
    """Rewrite `path` with the experiment settings only (a copy of the old file is kept next to it)."""
    yaml = _yaml()
    path = Path(path)
    saved = yaml.safe_load(path.read_text()) or {}
    if saved.get("defaults"):
        return {"dropped": [], "overrides": []}
    clean, dropped, overrides = experiment_settings(saved, repo_root)
    if backup_suffix:
        shutil.copy2(path, path.with_name(path.name + backup_suffix))
    header = ("# Experiment settings only; the framework defaults come from the defaults list below\n"
              "# (global_config.yaml, src/configs/src_paths.yaml, src/configs/eqdiff_model.yaml).\n")
    path.write_text(header + yaml.safe_dump(clean, sort_keys=False, default_flow_style=False))
    log(f"  {path}: removed {len(dropped)} default keys; kept {len(clean) - 2} experiment keys"
        + (f"; kept as overrides (differ from the defaults): {overrides}" if overrides else ""))
    return {"dropped": dropped, "overrides": overrides}
