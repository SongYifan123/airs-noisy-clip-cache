"""Validate saved run coverage and materialize replayable support/noise manifests."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("MKL_NUM_THREADS","4")
os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
import numpy as np
from reliable_cache.data import make_splits
from reliable_cache.methods import corrupt_labels

manifestdir=ROOT/"results/manifests";manifestdir.mkdir(parents=True,exist_ok=True)
report={"status":"PASS","files":[]}
for dataset in ["cifar10","cifar100","eurosat"]:
    path=ROOT/f"results/main_{dataset}.jsonl"
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    config=rows[0]["effective_config"]
    original_hash=hashlib.sha256((ROOT/"configs/main.json").read_bytes()).hexdigest()
    assert all(r["config_sha256"]==original_hash and not r["exploratory"] for r in rows)
    keyfields=["seed","shots","noise_type","noise_rate","method"]
    keys={tuple(r[k] for k in keyfields) for r in rows}
    assert len(rows)==len(keys)==350
    expected={(s,k,n,r,m) for s in config["seeds"] for k in config["shots"] for n in config["noise_types"]
              for r in config["noise_rates"] for m in config["methods"] if n=="symmetric" or r>0}
    assert keys==expected
    directory=ROOT/f"features/{dataset}"
    meta=json.loads((directory/"metadata.json").read_text())
    y=np.load(directory/"labels.npy");text=np.load(directory/"text.npy")
    splits=make_splits(y[:meta["train_n"]],y[meta["train_n"]:],config)
    transition=text@text.T;np.fill_diagonal(transition,-np.inf)
    manifest={"dataset":dataset,"config_sha256":original_hash,"splits":splits,
              "semantic_transition":transition.argmax(1).tolist(),"conditions":[]}
    for s in config["seeds"]:
        pool=np.asarray(splits[str(s)]["support"]).reshape(len(text),max(config["shots"]))
        val=np.asarray(splits[str(s)]["val"])
        assert not set(pool.flatten()).intersection(val)
        for k in config["shots"]:
            ids=pool[:,:k].flatten()
            assert np.all(ids<meta["train_n"])
            for kind in config["noise_types"]:
                for rate in config["noise_rates"]:
                    if kind!="symmetric" and rate==0:continue
                    noise_seed=s*1009+k*23+(0 if kind=="symmetric" else 1)
                    observed=corrupt_labels(y[ids],rate,kind,noise_seed,text)
                    assert np.count_nonzero(observed!=y[ids])==round(rate*len(ids))
                    match=[r for r in rows if r["seed"]==s and r["shots"]==k and r["noise_type"]==kind and r["noise_rate"]==rate]
                    for r in match:
                        assert r["observed_class_counts"]==np.bincount(observed,minlength=len(text)).tolist()
                        assert np.isfinite(r["accuracy"]) and 0<=r["accuracy"]<=1
                        assert r["zero_shot_fallback"]==(r["alpha"]==0)
                        assert abs(r["class_minus_global_error_mass"]-r["error_mass_identity_rhs"])<1e-10
                        if r["alpha"]==0:
                            zero=next(z for z in match if z["method"]=="zero_shot")
                            assert r["accuracy"]==zero["accuracy"]
                    manifest["conditions"].append({"seed":s,"shots":k,"noise_type":kind,"noise_rate":rate,
                        "support_indices":ids.tolist(),"clean_labels_generator_only":y[ids].tolist(),
                        "observed_labels":observed.tolist(),"noise_seed":noise_seed})
    target=manifestdir/f"main_{dataset}.json";target.write_text(json.dumps(manifest,indent=2))
    report["files"].append({"path":str(path.relative_to(ROOT)),"rows":len(rows),
                            "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                            "support_manifest":str(target.relative_to(ROOT))})
(ROOT/"results/audit.json").write_text(json.dumps(report,indent=2))
print("AUDIT_PASS: complete unique coverage; split separation; exact corruption replay; identity; alpha-zero equivalence")
