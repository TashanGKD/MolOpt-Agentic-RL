"""Experiment configuration loader supporting YAML, JSON, and TOML files.

Allows learners to run reproducible, isolated experiments (e.g. `configs/v1.yaml`
vs `configs/v2.yaml`) via `--config`, while still allowing any explicit CLI flag
to override values from the config file.
"""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path
from typing import Any

import yaml


def load_experiment_config(path: str | Path) -> dict[str, Any]:
    """Load an experiment configuration file (.yaml, .yml, .json, or .toml)."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    suffix = cfg_path.suffix.lower()
    raw_text = cfg_path.read_text(encoding="utf-8")

    if suffix in (".yaml", ".yml"):
        data = yaml.safe_load(raw_text)
    elif suffix == ".json":
        data = json.loads(raw_text)
    elif suffix == ".toml":
        data = tomllib.loads(raw_text)
    else:
        raise ValueError(f"Unsupported config format '{suffix}'. Use .yaml, .yml, .json, or .toml.")

    if not isinstance(data, dict):
        raise ValueError(f"Config file {cfg_path} must contain a top-level mapping/object.")
    return data


def _coerce_value(action: argparse.Action, value: Any) -> Any:
    """Coerce config values to match the argparse action's expected type (e.g. Path)."""
    if value is None:
        return None
    if action.type is Path and isinstance(value, str):
        return Path(value)
    if action.nargs in ("*", "+") and isinstance(value, list) and action.type is Path:
        return [Path(v) if isinstance(v, str) else v for v in value]
    return value


def parse_args_with_config(
    parser: argparse.ArgumentParser,
    *,
    section: str,
    argv: list[str] | None = None,
) -> argparse.Namespace:
    """Parse CLI args with optional `--config <file>` defaults for `section`.

    Precedence (highest to lowest):
      1. Explicit CLI flags passed on the command line
      2. Values inside the specified `section` of `--config`
      3. `parser` built-in defaults
    """
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None)
    pre_args, _ = pre_parser.parse_known_args(argv)

    if pre_args.config is not None:
        full_cfg = load_experiment_config(pre_args.config)
        section_cfg = full_cfg.get(section, {})
        if not isinstance(section_cfg, dict):
            raise ValueError(f"Section '{section}' in {pre_args.config} must be a mapping.")

        actions_by_dest = {action.dest: action for action in parser._actions}
        unknown_keys = [k for k in section_cfg if k not in actions_by_dest]
        if unknown_keys:
            raise ValueError(
                f"Unknown keys in section '{section}' of {pre_args.config}: {unknown_keys}"
            )

        coerced_defaults = {
            key: _coerce_value(actions_by_dest[key], val)
            for key, val in section_cfg.items()
        }
        parser.set_defaults(**coerced_defaults)

    return parser.parse_args(argv)
