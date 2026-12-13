"""Generate every reported number and plot directly from immutable JSONL."""
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tmp" / "matplotlib"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t

DATASETS = ["cifar10", "cifar100", "eurosat"]
NAMES = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "eurosat": "EuroSAT"}
METHODS = ["zero_shot", "tip_adapter", "global_normalized", "class_normalized", "shuffled_class_normalized"]
LABELS = {"zero_shot": "Zero-shot CLIP", "tip_adapter": "Uniform cache", "global_normalized": "Global reliability",
          "class_normalized": "Class-normalized", "shuffled_class_normalized": "Shuffled within class"}
COLORS = {"zero_shot": "#222222", "tip_adapter": "#888888", "global_normalized": "#2878b5",
          "class_normalized": "#d45c29", "shuffled_class_normalized": "#a2a673"}
rows = []
for dataset in DATASETS:
    path = ROOT / f"results/main_{dataset}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Formal dataset incomplete: {path}")
    block = [json.loads(line) for line in path.read_text().splitlines()]
    if len(block) != 350:
        raise ValueError(f"Incomplete formal run: {dataset}, {len(block)} rows; expected 350")
    rows.extend(block)
small = [json.loads(line) for line in (ROOT / "results/main_val2_cifar10.jsonl").read_text().splitlines()]
if len(small) != 350:
    raise ValueError("Incomplete reduced-validation run")


def summarize(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    radius = float(t.ppf(.975, len(values)-1) * sd / np.sqrt(len(values))) if len(values) > 1 else None
    return {"mean": mean, "sd": sd, "n": len(values), "ci95": [mean-radius, mean+radius] if radius is not None else None,
            "seed_values": values.tolist()}


def select(source, dataset, shots, kind, rate, method, field="accuracy"):
    kind = "symmetric" if rate == 0 else kind
    return [r[field] * 100 for r in source if r["dataset"] == dataset and r["shots"] == shots and
            r["noise_type"] == kind and r["noise_rate"] == rate and r["method"] == method]


grouped = defaultdict(list)
for r in rows:
    grouped[(r["dataset"],r["shots"],r["noise_type"],r["noise_rate"],r["method"])].append(r)
summary = {"protocol": json.loads((ROOT / "configs/main.json").read_text()), "formal_row_count": len(rows),
           "unit": "percentage points; uncertainty across five paired seeds", "conditions": [], "primary_contrasts": []}
for key, group in sorted(grouped.items()):
    group.sort(key=lambda r:r["seed"])
    dataset, shots, kind, rate, method = key
    summary["conditions"].append({"dataset":dataset,"shots":shots,"noise_type":kind,"noise_rate":rate,"method":method,
        **summarize([r["accuracy"]*100 for r in group]),
        "macro_accuracy":summarize([r["macro_accuracy"]*100 for r in group]),
        "positive_accuracy":summarize([r["positive_accuracy"]*100 for r in group]),
        "fallback_fraction":float(np.mean([r["zero_shot_fallback"] for r in group]))})
for dataset in DATASETS:
    for baseline in ["tip_adapter","global_normalized"]:
        differences = []
        for seed in summary["protocol"]["seeds"]:
            deltas = []
            for rate in [.2,.4,.6]:
                by_method = {r["method"]:r for r in rows if r["dataset"]==dataset and r["seed"]==seed and
                    r["shots"]==16 and r["noise_type"]=="symmetric" and r["noise_rate"]==rate}
                deltas.append(100*(by_method["class_normalized"]["accuracy"]-by_method[baseline]["accuracy"]))
            differences.append(float(np.mean(deltas)))
        summary["primary_contrasts"].append({"dataset":dataset,"baseline":baseline,"formal_primary":dataset=="cifar10",
                                               **summarize(differences)})
summary["validation_budget"] = []
for name, source in [("8 clean/class", rows),("2 clean/class",small)]:
    for method in METHODS:
        selected = [r for r in source if r["dataset"]=="cifar10" and r["shots"]==16 and
                    r["noise_type"]=="symmetric" and r["noise_rate"]>0 and r["method"]==method]
        per_seed = [np.mean([r["accuracy"]*100 for r in selected if r["seed"]==seed]) for seed in summary["protocol"]["seeds"]]
        positive = [np.mean([r["positive_accuracy"]*100 for r in selected if r["seed"]==seed]) for seed in summary["protocol"]["seeds"]]
        summary["validation_budget"].append({"budget":name,"method":method,**summarize(per_seed),
            "positive_accuracy":summarize(positive),"fallback_fraction":float(np.mean([r["zero_shot_fallback"] for r in selected]))})
summary["source_files"] = [f"results/main_{d}.jsonl" for d in DATASETS] + ["results/main_val2_cifar10.jsonl"]
(ROOT / "results/summary.json").write_text(json.dumps(summary,indent=2))
with (ROOT / "results/all_conditions.csv").open("w",newline="") as stream:
    fields=["dataset","validation_per_class","seed","shots","noise_type","noise_rate","method","accuracy","macro_accuracy","positive_accuracy","alpha","beta","val_accuracy","zero_shot_fallback","weighted_error_mass","class_minus_global_error_mass"]
    writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows+small)

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"ps.fonttype":42})
figdir=ROOT / "paper/figures";figdir.mkdir(parents=True,exist_ok=True)
for kind in ["symmetric","semantic"]:
    shown_shots=[4,16] if kind=="symmetric" else [16]
    fig, axes=plt.subplots(len(shown_shots),3,figsize=(7.1,4.25 if kind=="symmetric" else 2.5),sharex=True,constrained_layout=True)
    axes=np.atleast_2d(axes)
    for rowid,shots in enumerate(shown_shots):
        for col,dataset in enumerate(DATASETS):
            ax=axes[rowid,col]
            for method in METHODS:
                values=[summarize(select(rows,dataset,shots,kind,r,method)) for r in [0,.2,.4,.6]]
                mean=np.asarray([v["mean"] for v in values]);sd=np.asarray([v["sd"] for v in values]);x=[0,20,40,60]
                ax.plot(x,mean,color=COLORS[method],lw=1.5,marker="o",ms=2.3,label=LABELS[method],linestyle="--" if method=="zero_shot" else "-")
                ax.fill_between(x,mean-sd,mean+sd,color=COLORS[method],alpha=.10,linewidth=0)
            ax.set_title(f"{NAMES[dataset]}, {shots} shots",fontsize=9)
            ax.set_xticks([0,20,40,60]);ax.grid(axis="y",alpha=.15)
            if col==0:ax.set_ylabel("Accuracy (%)")
            if rowid==len(shown_shots)-1:ax.set_xlabel("Support-label noise (%)")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncol=3,frameon=False,fontsize=8)
    fig.savefig(figdir/f"accuracy_{kind}.pdf",bbox_inches="tight")
    fig.savefig(figdir/f"accuracy_{kind}.png",dpi=180,bbox_inches="tight");plt.close(fig)

fig,ax=plt.subplots(figsize=(3.4,2.55),constrained_layout=True)
for dataset,color in zip(DATASETS,["#2878b5","#d45c29","#57965d"]):
    x,y=[],[]
    for r in rows:
        if r["dataset"]==dataset and r["method"]=="class_normalized" and r["noise_rate"]>0:
            match=next(q for q in rows if q["dataset"]==dataset and q["method"]=="global_normalized" and all(q[k]==r[k] for k in ["seed","shots","noise_type","noise_rate"]))
            x.append(100*r["class_minus_global_error_mass"]);y.append(100*(r["accuracy"]-match["accuracy"]))
    ax.scatter(x,y,s=11,alpha=.55,color=color,label=NAMES[dataset])
ax.axhline(0,color="gray",lw=.7);ax.axvline(0,color="gray",lw=.7)
ax.set_xlabel("Change in nominal wrong-label\nmass fraction (pp)");ax.set_ylabel("Accuracy change vs global (pp)")
ax.legend(frameon=False,fontsize=7);fig.savefig(figdir/"mass_vs_accuracy.pdf",bbox_inches="tight")
fig.savefig(figdir/"mass_vs_accuracy.png",dpi=180,bbox_inches="tight");plt.close(fig)

def texvalue(values):
    s=summarize(values);return f"{s['mean']:.2f} $\\pm$ {s['sd']:.2f}"
lines=[r"\begin{tabular}{llrrrr}",r"\toprule",r"Dataset & Noise & Uniform & Global & Class & Shuffled \\",r"\midrule"]
for dataset in DATASETS:
    for rate in [0,.2,.4,.6]:
        cells=[NAMES[dataset] if rate==0 else "",f"{int(rate*100)}\\%"]
        cells += [texvalue(select(rows,dataset,16,"symmetric",rate,m)) for m in METHODS[1:]]
        lines.append(" & ".join(cells)+r" \\")
    lines.append(r"\addlinespace")
lines += [r"\bottomrule",r"\end{tabular}"]
(ROOT / "paper/table_main.tex").write_text("\n".join(lines)+"\n")
lines=[r"\begin{tabular}{llrr}",r"\toprule",r"Dataset & Reference & Mean $\pm$ SD & 95\% interval \\",r"\midrule"]
for contrast in summary["primary_contrasts"]:
    name=NAMES[contrast["dataset"]]
    ref="Uniform" if contrast["baseline"]=="tip_adapter" else "Global"
    low,high=contrast["ci95"]
    lines.append(f"{name} & {ref} & {contrast['mean']:+.2f} $\\pm$ {contrast['sd']:.2f} & $[{low:+.2f},{high:+.2f}]$"+r" \\")
lines += [r"\bottomrule",r"\end{tabular}"]
(ROOT/"paper/table_contrasts.tex").write_text("\n".join(lines)+"\n")
lines=[r"\begin{tabular}{lrrrrrr}",r"\toprule",r"& \multicolumn{3}{c}{8 clean validation labels/class} & \multicolumn{3}{c}{2 clean validation labels/class} \\",
       r"Method & Full grid & $\alpha>0$ & Zero/15 & Full grid & $\alpha>0$ & Zero/15 \\",r"\midrule"]
for method in METHODS[1:]:
    cells=[LABELS[method]]
    for budget in ["8 clean/class","2 clean/class"]:
        r=next(x for x in summary["validation_budget"] if x["method"]==method and x["budget"]==budget)
        p=r["positive_accuracy"]
        cells += [f"{r['mean']:.2f} $\\pm$ {r['sd']:.2f}",f"{p['mean']:.2f} $\\pm$ {p['sd']:.2f}",str(round(r["fallback_fraction"]*15))]
    lines.append(" & ".join(cells)+r" \\")
lines += [r"\bottomrule",r"\end{tabular}"]
(ROOT/"paper/table_validation.tex").write_text("\n".join(lines)+"\n")
from supplement_results import build_supplement
build_supplement()
print("COMPLETE: 1050 formal rows, 350 reduced-validation rows, generated summaries, CSV, plots and tables")
