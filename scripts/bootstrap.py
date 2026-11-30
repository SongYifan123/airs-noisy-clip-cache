"""Fetch pinned upstream code and public data. No account or paid API needed."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--datasets", nargs="*", default=[])
parser.add_argument("--weights", action="store_true")
parser.add_argument("--upstream", action="store_true")
parser.add_argument("--mirror", default="https://huggingface.co")
args = parser.parse_args()


def checked_download(url, path, sha256):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == sha256:
                print("Verified existing", path.name, flush=True)
                return
    partial = path.with_suffix(path.suffix + ".partial")
    subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--continue-at", "-",
                    "--connect-timeout", "20", "--output", str(partial), url], check=True)
    with partial.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != sha256:
        raise ValueError(f"SHA256 mismatch for {path.name}: {actual}")
    partial.replace(path)
    print("Verified", path.name, flush=True)


if args.upstream:
    target = ROOT / "third_party" / "tip-adapter"
    revision = "d0e2d6f8c5feb8b6ce937b757810761f7155d4d5"
    if not target.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "https://github.com/gaopengcuhk/Tip-Adapter.git", str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--detach", revision], check=True)
if args.weights:
    digest = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
    checked_download(f"https://openaipublic.azureedge.net/clip/models/{digest}/ViT-B-32.pt",
                     ROOT / "weights" / "ViT-B-32.pt", digest)
lock = json.loads((ROOT / "configs" / "data-lock.json").read_text())
for dataset in args.datasets:
    if dataset not in {"cifar10", "cifar100", "eurosat"}:
        raise ValueError(dataset)
    for key, entry in lock.items():
        if key.startswith(dataset + "-"):
            url = f"{args.mirror.rstrip('/')}/datasets/{entry['repo']}/resolve/{entry['revision']}/{entry['path']}"
            checked_download(url, ROOT / "data" / f"{key}.parquet", entry["sha256"])
