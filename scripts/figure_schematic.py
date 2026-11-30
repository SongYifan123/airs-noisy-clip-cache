"""A labeled toy cache diagram, independent of benchmark results."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"tmp/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42})
fig,ax=plt.subplots(figsize=(3.3,2.05),constrained_layout=True)
x=[0,1,2]; correct=[2,3.6,2]; erroneous=[2,.4,2]
ax.bar(x,correct,width=.5,color="#2878b5",label="Class A: correct labels")
ax.bar(x,erroneous,bottom=correct,width=.5,color="#d45c29",label="Class B: wrong labels")
for i,(a,b) in enumerate(zip(correct,erroneous)):
    ax.text(i,a/2,f"{a:g}",ha="center",va="center",color="white")
    ax.text(i,a+b/2,f"{b:g}",ha="center",va="center",color="white")
ax.set_xticks(x,["Uniform","Global","Class"])
ax.set_ylabel("Nominal vote mass (weight units)")
ax.set_ylim(0,4.4);ax.set_yticks([0,1,2,3,4])
ax.spines[["top","right"]].set_visible(False)
ax.set_title("Toy example: r(A)=0.9, r(B)=0.1",fontsize=8)
ax.legend(loc="lower center",bbox_to_anchor=(.5,1.15),frameon=False,ncol=1,fontsize=7)
directory=ROOT/"paper/figures";directory.mkdir(parents=True,exist_ok=True)
fig.savefig(directory/"mass_schematic.pdf",bbox_inches="tight")
fig.savefig(directory/"mass_schematic.png",bbox_inches="tight",dpi=180)
print("Generated explicitly labeled toy schematic")
