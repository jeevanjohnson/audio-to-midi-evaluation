"""Where this machine keeps large files (datasets, runs, caches).

Every other module asks this one for paths. Resolution order:
A2M_WORK_DIR env var, then work_dir in configs/local.yaml, then <repo>/work.
"""

import os
from pathlib import Path

import yaml

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
LOCAL_CONFIG: Path = REPO_ROOT / "configs" / "local.yaml"
ENV_FILE: Path = REPO_ROOT / ".env"


def read_local_config() -> dict[str, str]:
    if not LOCAL_CONFIG.exists():
        return {}
    loaded = yaml.safe_load(LOCAL_CONFIG.read_text(encoding="utf-8"))
    return loaded or {}


def work_dir() -> Path:
    from_env = os.environ.get("A2M_WORK_DIR")
    if from_env:
        return Path(from_env)
    from_config = read_local_config().get("work_dir")
    if from_config:
        return Path(from_config)
    return REPO_ROOT / "work"


def datasets_dir() -> Path:
    return work_dir() / "datasets"


def runs_dir() -> Path:
    return work_dir() / "runs"


def cache_dir() -> Path:
    return work_dir() / "cache"


def results_dir() -> Path:
    return REPO_ROOT / "results"


def load_env_file() -> None:
    """Copy KEY=value lines from the git-ignored .env into os.environ."""
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        if "=" not in line or line.strip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def point_model_caches_at_work_dir() -> None:
    """Keep torch and Hugging Face downloads off the system drive."""
    caches = cache_dir()
    os.environ.setdefault("TORCH_HOME", str(caches / "torch"))
    os.environ.setdefault("HF_HOME", str(caches / "huggingface"))
    os.environ.setdefault("MT3_CHECKPOINT_DIR", str(caches / "mt3_checkpoints"))
    # mt3-infer clones multi-GB checkpoint repos into the temp folder first.
    temp = caches / "tmp"
    temp.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = os.environ["TEMP"] = str(temp)
    # Model libraries print non-ASCII symbols, which crash a cp1252 Windows console.
    os.environ.setdefault("PYTHONUTF8", "1")
