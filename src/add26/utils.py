"""Shared helpers: config loading, seeding, versioned experiment folders."""
import datetime
import os
import random
import re
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = ROOT / "experiments"


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def next_version_dir():
    EXP_ROOT.mkdir(exist_ok=True)
    nums = [int(m.group(1)) for p in EXP_ROOT.iterdir() if (m := re.fullmatch(r"v(\d+)", p.name))]
    return EXP_ROOT / f"v{max(nums, default=0) + 1}"


def create_experiment(note, config_path=None):
    """Create experiments/v<N+1>/ with logs/, scores/, checkpoints/, config snapshot and NOTES.md."""
    while True:  # atomic claim: parallel jobs started in the same second must not share a folder
        exp = next_version_dir()
        try:
            exp.mkdir()
            break
        except FileExistsError:
            continue
    # optional: keep checkpoints on another disk (env ADD26X_CKPT_ROOT), symlinked into the experiment folder
    ck_root = Path(os.environ.get("ADD26X_CKPT_ROOT", str(EXP_ROOT / "_ckpt")))
    if ck_root.is_dir():
        (ck_root / exp.name).mkdir(parents=True, exist_ok=True)
        (exp / "checkpoints").symlink_to(ck_root / exp.name)
    else:
        (exp / "checkpoints").mkdir(parents=True)
    for sub in ("scores", "logs"):
        (exp / sub).mkdir(parents=True)
    if config_path:
        shutil.copy(config_path, exp / "config.yaml")
    (exp / "NOTES.md").write_text(
        f"# {exp.name}\n\n- created: {datetime.datetime.now():%Y-%m-%d %H:%M}\n- note: {note}\n"
        f"- config: {config_path or '-'}\n\n## Results (dev EER %)\n\n")
    return exp
