"""YAML config file -> argparse defaults for the stand-alone scripts (command-line flags still win).

A config file has one section per script (e.g. ``cache:``, ``embed:``, ``train:``, ``predict:``); keys are the option
names with ``_`` or ``-``. Unknown keys raise, so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, Optional, Sequence


def load_section(path: str, section: str) -> Dict[str, Any]:
    import yaml
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    if section not in cfg:
        raise SystemExit(f"{path}: no '{section}:' section (has {sorted(cfg)})")
    return {k.replace("-", "_"): v for k, v in (cfg[section] or {}).items()}


def apply_yaml_defaults(ap: argparse.ArgumentParser, section: str, argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Read ``--config`` from argv (the parser must define it) and set the section's keys as parser defaults."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args(sys.argv[1:] if argv is None else argv)
    if not known.config:
        return {}
    vals = load_section(known.config, section)
    dests = {a.dest for a in ap._actions}
    bad = sorted(set(vals) - dests)
    if bad:
        raise SystemExit(f"{known.config} [{section}]: unknown keys {bad}")
    ap.set_defaults(**vals)
    return vals
