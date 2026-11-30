"""Restore raw result records from the public reproducibility archive."""
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
with zipfile.ZipFile(root / "artifacts/code_and_results.zip") as archive:
    for member in archive.infolist():
        parts = Path(member.filename).parts
        if parts and parts[0] == "results" and ".." not in parts:
            archive.extract(member, root)
print("Restored raw results; run scripts/report_results.py to regenerate plots and tables.")
