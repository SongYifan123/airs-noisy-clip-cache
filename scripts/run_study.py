"""Sequential CPU experiment runner. Existing immutable results are reused."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
python = sys.executable
config = json.loads((ROOT / "configs/main.json").read_text())
logdir = ROOT / "logs"
logdir.mkdir(exist_ok=True)


def run(args, logname):
    print("RUN", " ".join(args), flush=True)
    with (logdir / logname).open("a") as log:
        subprocess.run([python, *args], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("COMPLETE", logname, flush=True)


def result_ready(path):
    if not path.exists():return False
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    if len(rows)!=350:
        raise RuntimeError(f"Incomplete immutable run {path}: {len(rows)} rows. Preserve it and use a new output filename for recovery.")
    return True


for dataset in config["datasets"]:
    run(["scripts/prepare_features.py", "--config", "configs/main.json", "--dataset", dataset], f"study_features_{dataset}.log")
    if not result_ready(ROOT / f"results/main_{dataset}.jsonl"):
        run(["scripts/evaluate.py", "--config", "configs/main.json", "--dataset", dataset], f"study_eval_{dataset}.log")
    if dataset == "cifar10" and not result_ready(ROOT / "results/main_val2_cifar10.jsonl"):
        run(["scripts/evaluate.py", "--config", "configs/main.json", "--dataset", dataset,
             "--val-per-class", "2", "--output", "results/main_val2_cifar10.jsonl"], "study_eval_val2_cifar10.log")
print("COMPLETE ALL STUDY EXPERIMENTS", flush=True)
