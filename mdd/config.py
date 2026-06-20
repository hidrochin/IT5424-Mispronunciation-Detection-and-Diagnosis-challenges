"""
Global configuration: constants, seeding, device, and path resolution.

The defaults match the notebook (CELL 1, 2, 9). Paths auto-detect three layouts
in priority order so the same scripts run unchanged on Kaggle, on the local repo
checkout, or against a custom dataset directory passed on the command line.
"""
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---- pipeline constants (identical to the exp_tone notebook) ----------------
SEED = 42
SR = 16000                 # all audio resampled to 16 kHz
HOP = 320                  # wav2vec2 downsample factor (16 kHz -> 50 fps frames)
USE_PITCH = True
PITCH_DIM = 7              # [tone-shape, register, dreg, log-energy, voicing, zcr-creak, HNR]
BASE_MODEL = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"

TONES = ["0", "1", "2", "3", "4", "5"]

# ---- repo layout ------------------------------------------------------------
# this file lives at  submission/mdd/config.py  ->  REPO_ROOT is the parent of
# `submission/` (the directory that holds training/, testing/, private-test/).
SUBMISSION_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SUBMISSION_DIR.parent

DEFAULT_CHECKPOINT_DIR = SUBMISSION_DIR / "checkpoint"
DEFAULT_WORK_DIR = SUBMISSION_DIR / "work"


def device(prefer: str | None = None) -> str:
    """Resolve the compute device. `prefer` (e.g. 'cpu') overrides auto-detect."""
    if prefer:
        return prefer
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = SEED) -> None:
    """Seed python / numpy / torch (incl. CUDA) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# ---- dataset path resolution ------------------------------------------------
# Each split is searched for in: (1) an explicit override, (2) the Kaggle input
# mount, (3) the local repo checkout. The first one that exists wins.
_TRAIN_CANDIDATES = [
    "/kaggle/input/mdd-dataset/MDD-Challenge-2025-training-set",
    str(REPO_ROOT / "training" / "MDD-Challenge-2025-training-set"),
    str(SUBMISSION_DIR / "training" / "MDD-Challenge-2025-training-set"),
]
_PUBLIC_CANDIDATES = [
    "/kaggle/input/mdd-dataset/MDD-Challenge-2025-public-test",
    str(REPO_ROOT / "testing" / "MDD-Challenge-2025-public-test"),
    str(SUBMISSION_DIR / "testing" / "MDD-Challenge-2025-public-test"),
]
_PRIVATE_CANDIDATES = [
    "/kaggle/input/mdd-private-test/MDD-Challenge-2025-private-test",
    str(REPO_ROOT / "private-test" / "MDD-Challenge-2025-private-test"),
    str(SUBMISSION_DIR / "private-test" / "MDD-Challenge-2025-private-test"),
]


def _resolve(candidates, override, what, require_meta):
    cands = ([override] if override else []) + candidates
    for c in cands:
        root = Path(c)
        if (root / "metadata").exists() if require_meta else root.exists():
            return root
    raise FileNotFoundError(
        f"could not locate the {what} set. Tried:\n  "
        + "\n  ".join(str(c) for c in cands)
        + f"\nPass --{what}-root explicitly."
    )


def train_root(override: str | None = None) -> Path:
    return _resolve(_TRAIN_CANDIDATES, override, "train", require_meta=True)


def public_root(override: str | None = None) -> Path:
    return _resolve(_PUBLIC_CANDIDATES, override, "public", require_meta=True)


def private_root(override: str | None = None) -> Path:
    return _resolve(_PRIVATE_CANDIDATES, override, "private", require_meta=True)


@dataclass
class Paths:
    """Resolved filesystem locations for one run."""
    train: Path
    public: Path
    checkpoint_dir: Path
    work_dir: Path

    @property
    def ckpt(self) -> Path:
        return self.checkpoint_dir / "exp_tone.pt"

    @property
    def vocab(self) -> Path:
        return self.checkpoint_dir / "phoneme_vocab.json"

    @property
    def operating_point(self) -> Path:
        return self.checkpoint_dir / "operating_point.json"


def make_paths(train_override=None, public_override=None,
               checkpoint_dir=None, work_dir=None) -> Paths:
    ck = Path(checkpoint_dir) if checkpoint_dir else DEFAULT_CHECKPOINT_DIR
    wk = Path(work_dir) if work_dir else DEFAULT_WORK_DIR
    ck.mkdir(parents=True, exist_ok=True)
    wk.mkdir(parents=True, exist_ok=True)
    return Paths(
        train=train_root(train_override),
        public=public_root(public_override),
        checkpoint_dir=ck,
        work_dir=wk,
    )


def describe_device() -> None:
    """Print torch / device banner (mirrors CELL 1)."""
    import torch
    import torchaudio
    dev = device()
    print("torch     :", torch.__version__)
    print("torchaudio:", torchaudio.__version__)
    print("device    :", dev, "| n_gpu:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name}  {p.total_memory / 1e9:.1f} GB")
