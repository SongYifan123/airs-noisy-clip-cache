"""Small, local numerical and import witness; downloads nothing."""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
import torchvision
from reliable_cache.methods import cache_weights, corrupt_labels, predict
from reliable_cache.data import make_splits

torch.set_num_threads(4)
rng = np.random.default_rng(7)
f = rng.normal(size=(12, 8)).astype(np.float32)
f /= np.linalg.norm(f, axis=1, keepdims=True)
t = rng.normal(size=(3, 8)).astype(np.float32)
t /= np.linalg.norm(t, axis=1, keepdims=True)
y = np.arange(12) % 3
w = cache_weights("class_normalized", f, y, t)
for c in range(3):
    np.testing.assert_allclose(w[y == c].sum(), 4, rtol=1e-6)
assert np.all(corrupt_labels(y, 1.0, "symmetric", 3, t) != y)
for kind in ["symmetric", "semantic"]:
    noisy = corrupt_labels(y, 0.5, kind, 3, t)
    assert np.count_nonzero(noisy != y) == 6
z = np.zeros((2, 3), dtype=np.float32)
affinity = f[:2] @ f.T
np.testing.assert_allclose(predict(z, affinity, y, np.ones(12), 2, 4, 3),
                          z + 2 * np.exp(-4 * (1 - affinity)) @ np.eye(3)[y], rtol=1e-6)
raw = cache_weights("confidence", f, y, t)
glob = cache_weights("global_normalized", f, y, t)
np.testing.assert_allclose(predict(z, affinity, y, raw, 2 / raw.mean(), 4, 3),
                          predict(z, affinity, y, glob, 2, 4, 3), rtol=2e-6)
one = cache_weights("class_normalized", f[:3], y[:3], t)
np.testing.assert_allclose(one, np.ones(3), rtol=1e-6)
cfg = {"seeds": [11,22], "shots": [4,16], "val_per_class": 8,
       "max_test_per_class": 10, "evaluation_source": "train_holdout"}
labels = np.repeat(np.arange(3), 100)
splits = make_splits(labels, labels, cfg)
for seed in cfg["seeds"]:
    support, val = set(splits[str(seed)]["support"]), set(splits[str(seed)]["val"])
    assert support.isdisjoint(val) and support.isdisjoint(splits["test"]) and val.isdisjoint(splits["test"])
x = torch.randn(2, 3, 8, 8, generator=torch.Generator().manual_seed(0))
out = torch.nn.Conv2d(3, 4, 3)(x)
print("WITNESS", list(out.shape), "cpu", "torch=" + torch.__version__, "torchvision=" + torchvision.__version__)
print("PASS: class mass, exact corruption, original cache formula, CPU dispatch")
