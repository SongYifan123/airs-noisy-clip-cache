"""Create local course deliverables; publishes nothing to an external account."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"submission";out.mkdir(exist_ok=True)
required=[ROOT/"paper/main.pdf",ROOT/"results/summary.json",ROOT/"results/audit.json"]
for path in required:
    if not path.exists():raise FileNotFoundError(path)
code_files=[ROOT/"README.md",ROOT/"requirements.txt",ROOT/".gitignore"]
for folder in ["src","scripts","configs","results","docs"]:
    code_files.extend(p for p in (ROOT/folder).rglob("*") if p.is_file() and p.suffix in {".py",".json",".jsonl",".csv",".md"} and "__pycache__" not in p.parts)
with zipfile.ZipFile(out/"code_release.zip","w",compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(set(code_files)):
        archive.write(path,path.relative_to(ROOT))
paper_files=[p for p in (ROOT/"paper").rglob("*") if p.is_file() and p.suffix in {".tex",".bib",".sty",".bst",".pdf"}]
with zipfile.ZipFile(out/"paper_source.zip","w",compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(paper_files):archive.write(path,path.relative_to(ROOT/"paper"))
import shutil
shutil.copy2(ROOT/"paper/main.pdf",out/"AIRS_paper.pdf")
shutil.copy2(ROOT/"results/all_conditions.csv",out/"all_conditions.csv")
summary={p.name:{"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
         for p in out.iterdir() if p.is_file() and p.name!="checksums.json"}
(out/"checksums.json").write_text(json.dumps(summary,indent=2))
print("PACKAGED local PDF, paper source, code release and complete condition CSV; GitHub publication is separate")
