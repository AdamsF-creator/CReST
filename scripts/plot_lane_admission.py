"""Plot delay-matched changes in both primary endpoints of experiment 010."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN=Path(__file__).resolve().parents[1]/"results/experiment_010/ny_admission_v1"


def main():
    with (RUN/"paired_differences.csv").open() as file:
        rows=list(csv.DictReader(file))
    assert len(rows)==30
    delays=("D0","D5","D10","D30","R0_10")
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for ax,key,sign,title in zip(axes,("completed_difference","spillback_difference"),(1,-1),
                                 ("Additional completed trips","Reduction in spillback (lane-seconds)")):
        for i,(m,label) in enumerate((("old_b2","vs. B2"),("entry_future","vs. neighbor-enhanced"))):
            xs=[j+(-.13 if i==0 else .13) for j in range(5)]
            groups=[[sign*float(r[key]) for r in rows if r["delay"]==d and r["compared_to"]==m] for d in delays]
            assert all(len(group)==3 for group in groups)
            ys=[mean(g) for g in groups]
            ax.errorbar(xs,ys,yerr=[[y-min(g) for y,g in zip(ys,groups)],[max(g)-y for y,g in zip(ys,groups)]],
                        fmt=("o","s")[i],capsize=3,color=("#23667c","#b25e26")[i],label=label)
        ax.axhline(0,color="black",lw=.8)
        ax.set_xticks(range(5),["0","5","10","30","0–10\nrandom"])
        ax.set_xlabel("Neighbor message delay (s)")
        ax.grid(axis="y",alpha=.2)
        ax.set_title(title)
    axes[0].legend(loc="best",fontsize=8)
    fig.suptitle("Calibrated lane admission in New York high demand\nPositive values favor calibration. Marks: three-seed mean; bars: range.",fontsize=12)
    fig.savefig(RUN/"control_differences.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    main()
