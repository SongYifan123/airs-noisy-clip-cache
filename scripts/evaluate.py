"""Paired experiments using frozen features; validation selects all parameters."""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/pilot.json")
parser.add_argument("--dataset", default="cifar10")
parser.add_argument("--output", default=None)
parser.add_argument("--val-per-class", type=int, default=None)
args = parser.parse_args()
config_path = ROOT / args.config
config = json.loads(config_path.read_text())
if args.val_per_class is not None:
    if not 1 <= args.val_per_class <= config["val_per_class"]:
        raise ValueError("Reduced validation budget must lie in [1, original budget]")
    config["val_per_class"] = args.val_per_class
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = str(config["threads"])
import numpy as np
from reliable_cache.data import make_splits
from reliable_cache.methods import cache_weights, corrupt_labels, choose_hyperparameters, predict, mass_diagnostics

directory = ROOT / "features" / args.dataset
metadata = json.loads((directory / "metadata.json").read_text())
y = np.load(directory / "labels.npy")
f = np.load(directory / "vectors.npy", mmap_mode="r")
done = np.load(directory / "done.npy")
text = np.load(directory / "text.npy")
train_n = metadata["train_n"]
classes = len(text)
splits = make_splits(y[:train_n], y[train_n:], config)
stem = Path(args.config).stem
output = ROOT / (args.output or f"results/{stem}_{args.dataset}.jsonl")
output.parent.mkdir(parents=True, exist_ok=True)
if output.exists():
    raise FileExistsError(f"Refusing to overwrite immutable run: {output}")
query_offset = 0 if config.get("evaluation_source") == "train_holdout" else train_n
test_ids = np.asarray(splits["test"]) + query_offset
if not done[test_ids].all():
    raise ValueError("Test features are incomplete; prepare_features first")
test_f = np.asarray(f[test_ids])
test_y = y[test_ids]
zero_test = config["logit_scale"] * (test_f @ text.T)
base = {"dataset": args.dataset, "config": args.config,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "effective_config": config,
        "feature_provenance": metadata, "platform": platform.platform(), "test_n": len(test_y),
        "validation_per_class": config["val_per_class"], "exploratory": stem.startswith("pilot")}
start = time.perf_counter()
with output.open("w") as out:
    for seed in config["seeds"]:
        val_ids = np.asarray(splits[str(seed)]["val"])
        support_max = np.asarray(splits[str(seed)]["support"]).reshape(classes, max(config["shots"]))
        if not done[np.concatenate([val_ids, support_max.flatten()])].all():
            raise ValueError("Support or validation features are incomplete")
        assert not set(val_ids).intersection(support_max.flatten())
        zero_val = config["logit_scale"] * (f[val_ids] @ text.T)
        for shots in config["shots"]:
            support_ids = support_max[:, :shots].flatten()
            support_f = np.asarray(f[support_ids])
            val_affinity = f[val_ids] @ support_f.T
            test_affinity = test_f @ support_f.T
            for kind in config["noise_types"]:
                for rate in config["noise_rates"]:
                    if kind != config["noise_types"][0] and rate == 0:
                        continue
                    # Same RNG and permutation across rates gives nested changed-index sets.
                    noise_seed = seed * 1009 + shots * 23 + (0 if kind == "symmetric" else 1)
                    observed = corrupt_labels(y[support_ids], rate, kind, noise_seed, text)
                    diagnostics = mass_diagnostics(support_f, observed, y[support_ids], text,
                                                   config["reliability_temperature"])
                    for method in config["methods"]:
                        weights = cache_weights(method, support_f, observed, text,
                                                config["reliability_temperature"], seed + 51)
                        hp = {"alpha": 0.0, "beta": 1.0,
                              "val_accuracy": float(np.mean(zero_val.argmax(1) == y[val_ids]))}
                        if method != "zero_shot":
                            hp = choose_hyperparameters(zero_val, val_affinity, observed, weights,
                                                        y[val_ids], config["alphas"], config["betas"], classes)
                        positive_hp = hp.copy()
                        if method != "zero_shot":
                            positive_hp = choose_hyperparameters(zero_val, val_affinity, observed, weights,
                                y[val_ids], [a for a in config["alphas"] if a > 0], config["betas"], classes)
                        tick = time.perf_counter()
                        logits = predict(zero_test, test_affinity, observed, weights,
                                         hp["alpha"], hp["beta"], classes)
                        seconds = time.perf_counter() - tick
                        prediction = logits.argmax(axis=1)
                        positive_logits = predict(zero_test, test_affinity, observed, weights,
                            positive_hp["alpha"], positive_hp["beta"], classes)
                        correctness = prediction == test_y
                        per_class = [float(np.mean(correctness[test_y == c])) for c in range(classes)]
                        row = {**base, **diagnostics, "seed": seed, "shots": shots, "noise_type": kind,
                               "noise_rate": rate, "actual_noise_rate": float(np.mean(observed != y[support_ids])),
                               "method": method, **hp, "accuracy": float(correctness.mean()),
                               "macro_accuracy": float(np.mean(per_class)), "per_class_accuracy": per_class,
                               "cache_seconds": seconds, "zero_shot_fallback": hp["alpha"] == 0,
                               "positive_alpha": positive_hp["alpha"], "positive_beta": positive_hp["beta"],
                               "positive_accuracy": float(np.mean(positive_logits.argmax(1) == test_y)),
                               "weighted_error_mass": float(weights[observed != y[support_ids]].sum() / weights.sum()),
                               "weight_mean": float(weights.mean()), "weight_max": float(weights.max()),
                               "observed_class_counts": np.bincount(observed, minlength=classes).tolist()}
                        out.write(json.dumps(row) + "\n"); out.flush()
                    print(f"{args.dataset} seed={seed} shots={shots} noise={kind}:{rate} complete", flush=True)
    print(f"COMPLETE {output.name} seconds={time.perf_counter() - start:.1f}", flush=True)
