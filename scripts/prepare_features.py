"""Extract only the union of required support, validation and query images.

The mmap cache resumes at completed batches; it never requires an API key.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "tip-adapter"))
parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/pilot.json")
parser.add_argument("--dataset", default="cifar10")
args = parser.parse_args()
config = json.loads((ROOT / args.config).read_text())
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = str(config["threads"])
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tmp" / "matplotlib"))

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from reliable_cache.data import load_dataset, make_splits, prompts
import clip

torch.set_num_threads(config["threads"])
torch.set_num_interop_threads(1)
weight = ROOT / "weights" / "ViT-B-32.pt"
expected = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
if not weight.exists():
    raise FileNotFoundError("Run scripts/bootstrap.py --weights first")
with weight.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if digest != expected:
    raise ValueError("CLIP checkpoint SHA256 mismatch")
model, transform = clip.load(str(weight), device="cpu", jit=False)
model.eval()
train, test, train_y, test_y, classes = load_dataset(args.dataset, ROOT / "data", transform)
splits = make_splits(train_y, test_y, config)
train_ids = sorted({i for s in config["seeds"] for role in ["support", "val"] for i in splits[str(s)][role]})
query_offset = 0 if config.get("evaluation_source") == "train_holdout" else len(train)
ids = np.unique(np.asarray(train_ids + [query_offset + i for i in splits["test"]], dtype=np.int64))
all_y = np.concatenate([train_y, test_y])
directory = ROOT / "features" / args.dataset
directory.mkdir(parents=True, exist_ok=True)
description = {"dataset": args.dataset, "backbone": "ViT-B/32", "model_sha256": digest,
               "preprocessing": "official CLIP deterministic resize bicubic, center crop 224, RGB, normalization",
               "cache_augmentation": "one deterministic center crop; no stochastic cache augmentation",
               "classes": classes, "prompts": prompts(args.dataset, classes), "train_n": len(train),
               "test_n": len(test), "dimension": 512, "dtype": "float32",
               "train_source": getattr(train, "source", "torchvision official download"),
               "eurosat_split_seed": 718 if args.dataset == "eurosat" else None}
metadata_file = directory / "metadata.json"
if metadata_file.exists() and json.loads(metadata_file.read_text()) != description:
    raise RuntimeError("Existing feature cache has a different provenance; use a new cache directory")
metadata_file.write_text(json.dumps(description, indent=2))
np.save(directory / "labels.npy", all_y)
mode = "r+" if (directory / "vectors.npy").exists() else "w+"
vectors = np.lib.format.open_memmap(directory / "vectors.npy", mode=mode, dtype=np.float32,
                                  shape=(len(all_y), 512))
done_path = directory / "done.npy"
done = np.load(done_path) if done_path.exists() else np.zeros(len(all_y), dtype=bool)
if done.shape != (len(all_y),):
    raise ValueError("Corrupt completion bitmap")
with torch.inference_mode():
    text = model.encode_text(clip.tokenize(description["prompts"]))
    text = text / text.norm(dim=-1, keepdim=True)
    np.save(directory / "text.npy", text.float().numpy())
todo = ids[~done[ids]]
loader = DataLoader(Subset(ConcatDataset([train, test]), todo.tolist()),
                    batch_size=config["batch_size"], shuffle=False, num_workers=0)
print(json.dumps({"dataset": args.dataset, "requested_images": len(ids), "cached_images": int(done[ids].sum()),
                  "remaining_images": len(todo), "threads": config["threads"]}), flush=True)
start = time.perf_counter()
processed = 0
for images, _ in loader:
    with torch.inference_mode():
        feats = model.encode_image(images)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    batch_ids = todo[processed:processed + len(images)]
    features = feats.float().numpy()
    if not np.all(np.isfinite(features)):
        raise ValueError("Nonfinite CLIP features")
    vectors[batch_ids] = features
    vectors.flush()
    done[batch_ids] = True
    temp_done = directory / "done.tmp.npy"
    np.save(temp_done, done)
    temp_done.replace(done_path)
    processed += len(images)
    elapsed = time.perf_counter() - start
    progress = {"dataset": args.dataset, "processed_this_run": processed, "remaining": len(todo) - processed,
                "elapsed_seconds": elapsed, "images_per_second": processed / elapsed,
                "estimated_remaining_seconds": (len(todo) - processed) / (processed / elapsed)}
    (directory / "progress.json").write_text(json.dumps(progress, indent=2))
    if processed % (config["batch_size"] * 8) == 0 or processed == len(todo):
        print(json.dumps(progress), flush=True)
assert np.all(done[ids])
split_dir = ROOT / "results" / "splits"
split_dir.mkdir(parents=True, exist_ok=True)
stem = Path(args.config).stem
(split_dir / f"{stem}_{args.dataset}.json").write_text(json.dumps(splits, indent=2))
print("COMPLETE feature extraction", args.dataset, "seconds", round(time.perf_counter() - start, 2), flush=True)
