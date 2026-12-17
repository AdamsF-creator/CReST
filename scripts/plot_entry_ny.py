"""Standalone scientific plot from completed experiment009 CSV, no model imports."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = Path(__file__).resolve().parents[1]/"results/experiment_009/entry_ny_v1"
if __name__ == "__main__":
    with (RUN/"combined_summary.csv").open(encoding="utf-8",newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 60
    delays = ("D0","D5","D10","D30","R0_10")
    methods = (("old_b2","Old road model"),("entry_static","Lane snapshot"),
               ("entry_local","Local-history forecast"),("entry_future","Neighbor-enhanced forecast"))
    fig, axes = plt.subplots(2,2,figsize=(11,7.6),layout="constrained")
    metrics = (("completed_vehicles","Completed vehicles"),("all_observed_vehicle_stopped_p95_s","Stopped-time P95, excl. entry wait (s)"),
               ("mean_stopped_plus_buffer_after_warmup","Mean road-stopped + entry-buffer vehicles"),("continuous_spillback_lane_seconds","Continuous spillback (lane-s)"))
    for ax,(metric,title) in zip(axes.flat,metrics):
        for (kind,label),color,marker in zip(methods,("#666666","#0072B2","#E69F00","#009E73"),("x","o","s","^")):
            values = [[float(r[metric]) for r in rows if r["kind"]==kind and r["condition"]==d] for d in delays]
            avg = [mean(v) for v in values]
            low = [m-min(v) for m,v in zip(avg,values)]
            high = [max(v)-m for m,v in zip(avg,values)]
            ax.errorbar(range(5),avg,yerr=[low,high],color=color,marker=marker,label=label,lw=1.6,capsize=3,ms=5)
        ax.set_xticks(range(5),["0s","5s","10s","30s","Random\n0-10s"])
        ax.set_title(title,fontsize=11)
        ax.grid(alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(fontsize=8,frameon=False)
    fig.suptitle("NY high demand: 196 intersections, 15,841 fixed trips\nPoints: three-seed mean; bars: seed min-max (shared traffic demand)",fontsize=12)
    dest = RUN/"figures"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest/"control_comparison.png",dpi=190)
    fig.savefig(dest/"control_comparison.svg")
    plt.close(fig)
    print(dest/"control_comparison.png")
