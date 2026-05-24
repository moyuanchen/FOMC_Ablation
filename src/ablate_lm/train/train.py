"""Thin wrapper that launches nanoGPT/train.py with the right config.

We read a YAML hyperparameter file (e.g. configs/train_full.yaml), point it at
the right tokenized dataset directory under outputs/tokens/, and write
checkpoints into outputs/models/<run>/. The vendored nanoGPT/train.py is
invoked as a subprocess so it stays a pristine vendored copy.

Usage:
    python -m ablate_lm.train.train --config configs/train_full.yaml
    python -m ablate_lm.train.train --config configs/train_redacted.yaml
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from ablate_lm.paths import (
    NANOGPT, TOKENS_FULL, TOKENS_REDACTED, MODELS_FULL, MODELS_REDACTED, CONFIGS,
)


RUN_REGISTRY = {
    "full": (TOKENS_FULL, MODELS_FULL),
    "redacted": (TOKENS_REDACTED, MODELS_REDACTED),
}


def render_nanogpt_config(yaml_path: Path, tokens_dir: Path, out_dir: Path) -> str:
    """Render a temporary nanoGPT-style .py config from our YAML.

    nanoGPT's configurator.py exec()s a .py file and treats every top-level
    name assignment as a hyperparameter override. We materialize one here
    pointing dataset → tokens_dir and out_dir → models_dir/<run>/.
    """
    cfg = yaml.safe_load(yaml_path.read_text())
    lines = [
        "# auto-generated from " + str(yaml_path),
        f"out_dir = {str(out_dir)!r}",
        f"dataset_dir = {str(tokens_dir)!r}",
        # nanoGPT expects `dataset = '<name>'` and reads from data/<name>/{train,val}.bin.
        # We override its data path indirectly by giving it the absolute dir via dataset_dir,
        # but to keep its `os.path.join('data', dataset)` happy we set `dataset` to a relative
        # path that resolves correctly from inside nanoGPT/.
    ]
    # nanoGPT/train.py hardcodes `os.path.join('data', dataset)` — so we set `dataset` such
    # that `os.path.join('data', dataset)` from inside nanoGPT/ resolves to the absolute
    # tokens_dir. The cleanest trick: use a relative path computed from the cwd we'll
    # subprocess into (nanoGPT/), where ../outputs/tokens/<run>/.
    rel = os.path.relpath(tokens_dir, NANOGPT / "data")
    lines.append(f"dataset = {rel!r}")
    for k, v in cfg.items():
        lines.append(f"{k} = {v!r}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to train_*.yaml")
    ap.add_argument("--run", required=True, choices=list(RUN_REGISTRY),
                    help="which run: 'full' or 'redacted'")
    args = ap.parse_args(argv)

    tokens_dir, out_dir = RUN_REGISTRY[args.run]
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_py = render_nanogpt_config(Path(args.config), tokens_dir, out_dir)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     dir=NANOGPT / "config") as f:
        f.write(cfg_py)
        cfg_path = Path(f.name)
    rel_cfg = cfg_path.relative_to(NANOGPT)
    try:
        print(f"launching nanoGPT/train.py with {rel_cfg}", file=sys.stderr)
        subprocess.run(
            [sys.executable, "train.py", str(rel_cfg)],
            cwd=NANOGPT, check=True,
        )
    finally:
        cfg_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
