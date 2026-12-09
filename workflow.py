"""Paths and subprocess calls shared by the CIFAR and ImageNet-LT recipes."""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRAMEWORK = ROOT / "darl_framework"
GEN = ROOT / "generation"
SPLITS = ROOT / "splits"
DATA = Path(os.environ.get("RPB_DATA_ROOT", ROOT.parent / "data")).expanduser().resolve()
WORK = Path(os.environ.get("RPB_WORK", ROOT / "work")).expanduser().resolve()
DDPM_PY = os.environ.get("DDPM_PYTHON", sys.executable)


def preset(name):
    return json.loads((ROOT / "configs" / (name + ".json")).read_text())


def write_config(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
    return path


def run(script, *args, python=sys.executable, env=None):
    command = [str(python), str(script), *map(str, args)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=FRAMEWORK, check=True, env={**os.environ, **(env or {})})


def new_run(path):
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}. Choose a new RPB_WORK.")


def path_arg(value):
    return Path(value).expanduser().resolve()


def train_scorer(config, name, tag):
    config["name"] = str(WORK / "scorers")
    ratio = "ir256" if name == "imagenet" else "ir100"
    new_run(WORK / "scorers" / name / ratio / ("train_" + tag))
    config_path = write_config(WORK / "configs" / (name + "_scorer.json"), config)
    run(FRAMEWORK / "train_v2_id_only_scorer.py", "-c", config_path, "-id", tag)
