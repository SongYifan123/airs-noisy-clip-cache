from __future__ import annotations

import numpy as np
from torchvision import datasets
from torch.utils.data import Dataset
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]


class VerifiedParquet(Dataset):
    def __init__(self, keys, root, classes, transform, image_column="img", label_column="label"):
        import hashlib
        import pyarrow as pa
        import pyarrow.parquet as pq
        lock = json.loads((ROOT / "configs" / "data-lock.json").read_text())
        tables, source = [], []
        for key in keys:
            path = Path(root) / f"{key}.parquet"
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != lock[key]["sha256"]:
                    raise ValueError(f"Dataset SHA256 mismatch: {path}")
            tables.append(pq.read_table(path, memory_map=True))
            source.append(lock[key])
        self.table = pa.concat_tables(tables)
        self.targets = self.table[label_column].to_numpy().astype(np.int64)
        self.classes, self.transform, self.image_column, self.source = classes, transform, image_column, source

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        from io import BytesIO
        from PIL import Image
        image = Image.open(BytesIO(self.table[self.image_column][idx].as_py()["bytes"])).convert("RGB")
        return (self.transform(image) if self.transform else image), int(self.targets[idx])


class ParquetCIFAR10(Dataset):
    """Version-pinned University of Toronto parquet export of CIFAR-10."""
    classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

    def __init__(self, path, transform, split):
        import hashlib
        import pyarrow.parquet as pq
        expected = {"train": "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883",
                    "test": "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de"}
        with Path(path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected[split]:
                raise ValueError(f"Dataset parquet SHA256 mismatch: {path}")
        self.table = pq.read_table(path, columns=["img", "label"], memory_map=True)
        self.targets = self.table["label"].to_numpy().astype(np.int64)
        assert len(self.targets) == (50000 if split == "train" else 10000)
        self.transform = transform
        self.source = {"repository": "uoft-cs/cifar10", "revision": "0b2714987fa478483af9968de7c934580d0bb9a2",
                       "format": "parquet", "sha256": expected[split]}

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        from io import BytesIO
        from PIL import Image
        record = self.table["img"][idx].as_py()
        image = Image.open(BytesIO(record["bytes"])).convert("RGB")
        return (self.transform(image) if self.transform else image), int(self.targets[idx])


def load_dataset(name, root, transform=None, download=True):
    if name == "cifar10" and all((Path(root) / f"cifar10-{s}.parquet").is_file() for s in ["train", "test"]):
        train = ParquetCIFAR10(Path(root) / "cifar10-train.parquet", transform, "train")
        test = ParquetCIFAR10(Path(root) / "cifar10-test.parquet", transform, "test")
        return train, test, train.targets, test.targets, train.classes
    if name == "cifar100" and all((Path(root) / f"cifar100-{s}.parquet").is_file() for s in ["train", "test"]):
        names = json.loads((ROOT / "configs" / "cifar100-classes.json").read_text())
        train = VerifiedParquet(["cifar100-train"], root, names, transform, label_column="fine_label")
        test = VerifiedParquet(["cifar100-test"], root, names, transform, label_column="fine_label")
        assert len(train) == 50000 and len(test) == 10000
        return train, test, train.targets, test.targets, names
    if name in {"cifar10", "cifar100"}:
        constructor = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
        train = constructor(root, train=True, transform=transform, download=download)
        test = constructor(root, train=False, transform=transform, download=download)
        names = [s.replace("_", " ") for s in train.classes]
        return train, test, np.asarray(train.targets), np.asarray(test.targets), names
    if name == "eurosat":
        if all((Path(root) / f"eurosat-{s}.parquet").is_file() for s in ["train", "validation", "test"]):
            names = json.loads((ROOT / "configs" / "eurosat-classes.json").read_text())
            dataset = VerifiedParquet(["eurosat-train", "eurosat-validation", "eurosat-test"], root, names, transform, image_column="image")
            assert len(dataset) == 27000
            assert len(set(dataset.table["image_id"].to_pylist())) == 27000
        else:
            dataset = datasets.EuroSAT(root, transform=transform, download=download)
        targets = np.asarray(dataset.targets)
        from torch.utils.data import Subset
        train_idx, test_idx = [], []
        rng = np.random.default_rng(718)
        for c in np.unique(targets):
            ids = rng.permutation(np.flatnonzero(targets == c))
            n = int(0.8 * len(ids))
            train_idx.extend(ids[:n]); test_idx.extend(ids[n:])
        train_idx, test_idx = np.asarray(train_idx), np.asarray(test_idx)
        names = {"AnnualCrop": "annual crop land", "Forest": "forest", "HerbaceousVegetation": "herbaceous vegetation land", "Highway": "highway or road", "Industrial": "industrial buildings", "Pasture": "pasture land", "PermanentCrop": "permanent crop land", "Residential": "residential buildings", "River": "river", "SeaLake": "sea or lake"}
        train, test = Subset(dataset, train_idx.tolist()), Subset(dataset, test_idx.tolist())
        train.source = {"files": getattr(dataset, "source", "torchvision official download"), "resplit_seed": 718,
                        "resplit": "stratified 80/20 of the full 27000-image pool"}
        return train, test, targets[train_idx], targets[test_idx], [names[x] for x in dataset.classes]
    raise ValueError(name)


def make_splits(train_labels, test_labels, config):
    splits = {}
    maximum = max(config["shots"])
    classes = np.unique(train_labels)
    query_labels = train_labels if config.get("evaluation_source") == "train_holdout" else test_labels
    rng = np.random.default_rng(1701)
    test = []
    for c in np.unique(query_labels):
        ids = np.flatnonzero(query_labels == c)
        if config.get("max_test_per_class") is not None:
            ids = rng.permutation(ids)[:config["max_test_per_class"]]
        test.extend(ids.tolist())
    forbidden = set(test) if config.get("evaluation_source") == "train_holdout" else set()
    for seed in config["seeds"]:
        rng = np.random.default_rng(seed)
        support, val = [], []
        for c in classes:
            candidates = np.asarray([i for i in np.flatnonzero(train_labels == c) if i not in forbidden])
            ids = rng.permutation(candidates)
            if len(ids) < maximum + config["val_per_class"]:
                raise ValueError("Not enough training examples")
            support.extend(ids[:maximum].tolist())
            val.extend(ids[maximum:maximum + config["val_per_class"]].tolist())
        splits[str(seed)] = {"support": support, "val": val}
    splits["test"] = sorted(test)
    return splits


def prompts(name, classes):
    template = "a centered satellite photo of {}." if name == "eurosat" else "a photo of a {}."
    return [template.format(c) for c in classes]
