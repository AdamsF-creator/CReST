"""Summarize and plot experiment 012 against frozen NY high-demand baselines."""
import csv, gzip, json, statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R12 = ROOT / "results/experiment_012/ny_road_lane_admission_v1"
R11 = ROOT / "results/experiment_011/ny_committed_admission_v1"
R09 = ROOT / "results/experiment_009/entry_ny_v1"
delays = ("D0", "D5", "D10", "D30", "R0_10")
seeds = (11, 42, 1024)
methods = ("old_b2", "entry_future", "entry_calibrated", "entry_road_lane")
labels = {
    "old_b2": "B2 baseline",
    "entry_future": "Neighbor-enhanced (009)",
    "entry_calibrated": "Global committed rates (011)",
    "entry_road_lane": "Per-road-lane rates (012)",
}
report_labels = {
    "old_b2": "B2基线",
    "entry_future": "实验009邻居增强版",
    "entry_calibrated": "实验011全局车道系数",
    "entry_road_lane": "实验012逐道路车道系数",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def mean(values):
    return statistics.mean(values)


assert json.loads((R12 / "evaluation/verification.json").read_bytes())["status"] == "VERIFIED"
rows = {}
for row in read_csv(R09 / "combined_summary.csv"):
    if row["kind"] in ("old_b2", "entry_future"):
        rows[row["kind"], row["condition"], int(row["seed"])] = {
            "completed": int(row["completed_vehicles"]),
            "spill": float(row["continuous_spillback_lane_seconds"]),
            "p95": float(row["all_observed_vehicle_stopped_p95_s"]),
            "stopped_buffer": float(row["mean_stopped_plus_buffer_after_warmup"]),
        }


def add_frozen_runs(run_root, method, prefix):
    for row in read_csv(run_root / "evaluation/summary.csv"):
        delay = row["name"].replace(prefix, "")
        seed = int(row["seed"])
        case = run_root / "evaluation/cases" / f"original_seed{seed}_{row['name']}"
        with gzip.open(case / "network.csv.gz", "rt", newline="", encoding="utf-8") as f:
            network = list(csv.DictReader(f))
        post_warmup = network[600:]
        rows[method, delay, seed] = {
            "completed": int(row["completed_vehicles"]),
            "spill": float(row["continuous_spillback_lane_seconds"]),
            "p95": float(row["all_observed_vehicle_stopped_p95_s"]),
            "stopped_buffer": mean(int(r["road_stopped"]) + int(r["entry_buffer"]) for r in post_warmup),
        }


add_frozen_runs(R11, "entry_calibrated", "committed_")
add_frozen_runs(R12, "entry_road_lane", "road_lane_")
assert len(rows) == len(methods) * len(delays) * len(seeds), len(rows)


def avg(method, delay, metric):
    selected_delays = delays if delay == "ALL" else (delay,)
    return mean(rows[method, d, seed][metric] for d in selected_delays for seed in seeds)


summary = [
    {"method": method, "delay": delay,
     "completed_mean": avg(method, delay, "completed"),
     "spillback_lane_seconds_mean": avg(method, delay, "spill"),
     "stopped_p95_seconds_mean": avg(method, delay, "p95"),
     "stopped_plus_buffer_mean": avg(method, delay, "stopped_buffer")}
    for method in methods for delay in (*delays, "ALL")
]
with (R12 / "control_summary.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader(); writer.writerows(summary)

pairs = []
for delay in delays:
    for seed in seeds:
        new = rows["entry_road_lane", delay, seed]
        for baseline in methods[:3]:
            old = rows[baseline, delay, seed]
            pairs.append({
                "delay": delay, "seed": seed, "baseline": baseline,
                "completed_delta": new["completed"] - old["completed"],
                "spillback_delta_lane_seconds": new["spill"] - old["spill"],
                "jointly_better": new["completed"] > old["completed"] and new["spill"] < old["spill"],
            })
with (R12 / "paired_differences.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=pairs[0].keys())
    writer.writeheader(); writer.writerows(pairs)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
for i, method in enumerate(methods):
    axes[0].plot(range(5), [avg(method, delay, "completed") for delay in delays],
                 marker=("o", "s", "^", "D")[i], label=labels[method])
    axes[1].plot(range(5), [avg(method, delay, "spill") for delay in delays],
                 marker=("o", "s", "^", "D")[i], label=labels[method])
for ax, title, ylabel in zip(axes,
        ("Completed trips (higher is better)", "Continuous spillback (lower is better)"),
        ("Vehicles", "Lane-seconds")):
    ax.set_xticks(range(5), delays); ax.set_title(title); ax.set_ylabel(ylabel)
    ax.set_xlabel("Neighbor message delay"); ax.grid(axis="y", alpha=.25)
axes[0].legend(fontsize=8)
fig.suptitle("NY high-demand scenario: mean of three seeds")
fig.savefig(R12 / "control_comparison.png", dpi=180)
plt.close(fig)

# Prediction scores are descriptive averages over vehicle-window exposures.
validation = json.loads((R11 / "road_lane_validation.json").read_bytes())["validation_metrics"]["validation"]
overall = {m: {k: avg(m, "ALL", k) for k in ("completed", "spill", "p95", "stopped_buffer")} for m in methods}
best = overall["entry_road_lane"]
baseline = overall["entry_calibrated"]
all_delta = {k: best[k] - baseline[k] for k in best}
text = [
    "# 实验012：按具体下游道路车道估计接收能力",
    "",
    "## 研究问题与方法",
    "实验011发现，全网共用的车道编号系数可能掩盖不同道路、不同接收车道的差异。本轮按具体目标道路和车道估计受阻时的短时进车概率，并用全网车道编号率作平滑先验；训练数据仍只来自已保存的纽约训练轨迹。控制器、路网、需求、时长、延迟设置和随机种子保持不变。",
    "",
    "## 预测验证",
    f"在独立验证轨迹上，全网车道编号模型的 Brier 分数为 {validation['global_brier']:.4f}，逐道路车道收缩模型为 {validation['road_lane_shrunk_brier']:.4f}，相对变化 {100*(validation['road_lane_shrunk_brier']/validation['global_brier']-1):.1f}%。这是按车辆窗口统计的描述性预测误差；连续窗口并非独立样本，因此不作显著性推断。",
    "",
    "## 同条件闭环结果",
    "15组（5种延迟×3个种子）均通过仿真及独立复核后，与B2、实验009邻居增强版、实验011全网车道系数对照。表内为15组平均；完成行程越多越好，回溢车道·秒越少越好。",
    "",
    "|方案|完成行程均值↑|连续回溢（车道·秒）↓|停驶时间P95（秒）↓|道路停驶+入口排队均值↓|",
    "|---|---:|---:|---:|---:|",
]
for method in methods:
    x = overall[method]
    text.append(f"|{report_labels[method]}|{x['completed']:.1f}|{x['spill']:.1f}|{x['p95']:.1f}|{x['stopped_buffer']:.1f}|")
text += [
    "",
    f"相对实验011，实验012的完成行程变化为 {all_delta['completed']:+.1f} 辆，连续回溢变化为 {all_delta['spill']:+.1f} 车道·秒，P95停驶时间变化为 {all_delta['p95']:+.1f} 秒，道路停驶与入口排队均值变化为 {all_delta['stopped_buffer']:+.1f} 辆。",
    f"但实验012仍比实验009少完成 {overall['entry_future']['completed']-best['completed']:.1f} 辆、连续回溢多 {best['spill']-overall['entry_future']['spill']:.1f} 车道·秒；比B2少完成 {overall['old_b2']['completed']-best['completed']:.1f} 辆、连续回溢多 {best['spill']-overall['old_b2']['spill']:.1f} 车道·秒。因此，本轮实现了相对实验011的小幅改善，但没有胜过原有基线方案。",
    "",
    "![不同通信延迟下的完成行程与回溢对比](control_comparison.png)",
    "",
    "逐延迟、逐种子的配对差异见[配对结果](paired_differences.csv)，完整均值见[汇总表](control_summary.csv)。",
    "",
    "## 结论边界",
    "逐道路车道系数在留出轨迹上降低了预测误差，也比实验011的统一车道系数略好；但尚未超过实验009邻居增强版或B2。因此，现有证据支持“空间细分让预测更准、并带来有限闭环改善”，不支持“已得到更优控制策略”。3个种子是初步复现规模，结果只针对当前纽约仿真和固定需求。受阻进车比例不是车道的物理最大容量，也不能直接外推到真实道路。",
    "",
    "实验核验状态：[evaluation/verification.json](evaluation/verification.json)。协议：[experiment_012_protocol.md](../../../docs/experiment_012_protocol.md)。",
]
(R12 / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
print(json.dumps({"overall": overall, "delta_vs_011": all_delta, "validation": validation}, ensure_ascii=False, indent=2))
