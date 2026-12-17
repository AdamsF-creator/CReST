"""Build paired control and forecast reports for Experiment 013."""
import csv, gzip, json, statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/experiment_013/ny_age_blend_v1"
R12 = ROOT / "results/experiment_012/ny_road_lane_admission_v1"
R11 = ROOT / "results/experiment_011/ny_committed_admission_v1"
R09 = ROOT / "results/experiment_009/entry_ny_v1"
DELAYS = ("D0", "D5", "D10", "D30", "R0_10")
SEEDS = (11, 42, 1024)
METHODS = ("B2", "Neighbor-009", "Global-rate-011", "Lane-rate-012", "Age-blend-013")
LABEL = {
    "B2": "B2 baseline",
    "Neighbor-009": "Neighbor enhanced (009)",
    "Global-rate-011": "Global lane rates (011)",
    "Lane-rate-012": "Per-road lane rates (012)",
    "Age-blend-013": "Age-gated local/neighbor blend (013)",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def mean(values):
    return statistics.mean(values)


def add_run_rows(folder, method, prefix, target):
    for row in read_csv(folder / "evaluation/summary.csv"):
        delay = row["name"].replace(prefix, "")
        seed = int(row["seed"])
        case = folder / "evaluation/cases" / f"original_seed{seed}_{row['name']}"
        with gzip.open(case / "network.csv.gz", "rt", newline="", encoding="utf-8") as f:
            network = list(csv.DictReader(f))
        post = network[int(row["warmup_seconds"]):]
        target[method, delay, seed] = {
            "completed": int(row["completed_vehicles"]),
            "spill": float(row["continuous_spillback_lane_seconds"]),
            "p95": float(row["all_observed_vehicle_stopped_p95_s"]),
            "stopped_buffer": mean(int(x["road_stopped"]) + int(x["entry_buffer"]) for x in post),
            "max_red": float(row["max_demanded_red_s"]),
        }


def main():
    verify = json.loads((RUN / "evaluation/verification.json").read_bytes())
    assert verify["status"] == "VERIFIED" and verify["verified_cases"] == 15
    rows = {}
    for row in read_csv(R09 / "combined_summary.csv"):
        if row["kind"] in ("old_b2", "entry_future"):
            name = "B2" if row["kind"] == "old_b2" else "Neighbor-009"
            rows[name, row["condition"], int(row["seed"])] = {
                "completed": int(row["completed_vehicles"]),
                "spill": float(row["continuous_spillback_lane_seconds"]),
                "p95": float(row["all_observed_vehicle_stopped_p95_s"]),
                "stopped_buffer": float(row["mean_stopped_plus_buffer_after_warmup"]),
                "max_red": float(row["max_demanded_red_s"]),
            }
    add_run_rows(R11, "Global-rate-011", "committed_", rows)
    add_run_rows(R12, "Lane-rate-012", "road_lane_", rows)
    add_run_rows(RUN, "Age-blend-013", "ageblend_", rows)
    assert len(rows) == len(METHODS) * len(DELAYS) * len(SEEDS), len(rows)

    def avg(method, delay, metric):
        ds = DELAYS if delay == "ALL" else (delay,)
        return mean(rows[method, d, seed][metric] for d in ds for seed in SEEDS)

    summary = []
    for method in METHODS:
        for delay in (*DELAYS, "ALL"):
            summary.append(dict(method=method, delay=delay,
                completed_mean=avg(method, delay, "completed"),
                spillback_lane_seconds_mean=avg(method, delay, "spill"),
                stopped_p95_seconds_mean=avg(method, delay, "p95"),
                max_demanded_red_seconds_mean=avg(method, delay, "max_red"),
                stopped_plus_buffer_mean=avg(method, delay, "stopped_buffer")))
    with (RUN / "control_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader(); writer.writerows(summary)
    paired = []
    for delay in DELAYS:
        for seed in SEEDS:
            candidate = rows["Age-blend-013", delay, seed]
            for baseline in METHODS[:-1]:
                old = rows[baseline, delay, seed]
                paired.append(dict(delay=delay, seed=seed, baseline=baseline,
                    completed_delta=candidate["completed"]-old["completed"],
                    spillback_delta_lane_seconds=candidate["spill"]-old["spill"],
                    jointly_better=candidate["completed"]>old["completed"] and candidate["spill"]<old["spill"]))
    with (RUN / "paired_differences.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=paired[0].keys())
        writer.writeheader(); writer.writerows(paired)

    # Collapse prediction Brier scores across four horizons with exposure-weighting.
    brier_rows = read_csv(RUN / "forecast_brier_summary.csv")
    brier_all = {}
    for delay in DELAYS:
        for forecast in ("neighbor", "local", "age_blend"):
            selected = [r for r in brier_rows if r["delay"] == delay and
                        r["forecast"] == forecast and r["message_age"] == "ALL"]
            n = sum(int(r["samples"]) for r in selected)
            positives = sum(int(r["positive_samples"]) for r in selected)
            brier = sum(float(r["brier"])*int(r["samples"]) for r in selected)/n
            prevalence = positives/n
            null_brier = prevalence*(1-prevalence)
            brier_all[forecast, delay] = dict(brier=brier, positive_rate=prevalence,
                null_brier=null_brier, skill=(1-brier/null_brier) if null_brier else "", samples=n)
    pooled = {}
    for forecast in ("neighbor", "local", "age_blend"):
        selected = [r for r in brier_rows if r["forecast"] == forecast and r["message_age"] == "ALL"]
        n = sum(int(r["samples"]) for r in selected)
        positives = sum(int(r["positive_samples"]) for r in selected)
        brier = sum(float(r["brier"])*int(r["samples"]) for r in selected)/n
        prevalence = positives/n
        null_brier = prevalence*(1-prevalence)
        pooled[forecast] = dict(brier=brier, positive_rate=prevalence,
            null_brier=null_brier, skill=(1-brier/null_brier) if null_brier else "", samples=n)
    with (RUN / "forecast_brier_by_delay.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("delay", "forecast", "brier", "positive_rate",
            "prevalence_null_brier", "brier_skill_score", "samples"))
        writer.writeheader()
        for d in DELAYS:
            for forecast in ("neighbor", "local", "age_blend"):
                x = brier_all[forecast, d]
                writer.writerow(dict(delay=d, forecast=forecast, brier=x["brier"],
                    positive_rate=x["positive_rate"], prevalence_null_brier=x["null_brier"],
                    brier_skill_score=x["skill"], samples=x["samples"]))
    age_brier = {}
    for age in ("0-5s", "6-10s", "11-20s", "21s+", "no_message"):
        selected = [r for r in brier_rows if r["forecast"] in ("neighbor", "local", "age_blend")
                    and r["message_age"] == age]
        n = sum(int(r["samples"]) for r in selected)
        if n:
            for forecast in ("neighbor", "local", "age_blend"):
                sub = [r for r in selected if r["forecast"] == forecast]
                total = sum(int(r["samples"]) for r in sub)
                if total:
                    age_brier[age, forecast] = sum(float(r["brier"])*int(r["samples"]) for r in sub)/total

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    marks = ("o", "s", "^", "D", "P")
    for i, method in enumerate(METHODS):
        axes[0].plot(range(5), [avg(method, d, "completed") for d in DELAYS], marker=marks[i], label=LABEL[method])
        axes[1].plot(range(5), [avg(method, d, "spill") for d in DELAYS], marker=marks[i], label=LABEL[method])
    for ax, title, ylabel in zip(axes,
        ("Completed trips (higher is better)", "Continuous spillback (lower is better)"),
        ("Vehicles", "Lane-seconds")):
        ax.set_xticks(range(5), DELAYS); ax.set_title(title); ax.set_ylabel(ylabel)
        ax.set_xlabel("Neighbor-message delay"); ax.grid(axis="y", alpha=.25)
    axes[0].legend(fontsize=7)
    fig.suptitle("NY high-demand scenario: three-seed means")
    fig.savefig(RUN / "control_comparison.png", dpi=180)
    plt.close(fig)

    overall = {m: {k: avg(m, "ALL", k) for k in ("completed", "spill", "p95", "max_red", "stopped_buffer")} for m in METHODS}
    cand, prior = overall["Age-blend-013"], overall["Lane-rate-012"]
    local_improvement = 100*(pooled["age_blend"]["brier"]/pooled["neighbor"]["brier"]-1)
    text = [
        "# 实验013：基于消息年龄融合邻居预测与本地预测", "",
        "## 研究问题与方法",
        "实验012的逐道路车道模型在验证轨迹上更准，但闭环收益随延迟变化。代码审计发现，邻居增强 GRU 本身已经使用消息年龄和本地历史。本轮因此不重复训练时间模型，而是在原有邻居风险预测与冻结的本地历史风险预测之间加入显式融合：消息年龄每增加10秒，邻居预测权重减半；无邻居消息时只用本地预测。其它路段预测、逐车道校正、相位评分和执行规则保持实验012不变。该半衰期固定为10秒，未用正式测试结果调参。",
        "",
        "## 预测误差",
        f"在15组年龄融合控制器产生的闭环轨迹中，目标事件（车道入口20米内有停驶车）占比为 {pooled['neighbor']['positive_rate']*100:.2f}%。邻居预测的 Brier 分数为 {pooled['neighbor']['brier']:.5f}，本地预测为 {pooled['local']['brier']:.5f}，年龄融合为 {pooled['age_blend']['brier']:.5f}；按事件基准率计算的常数预测 Brier 为 {pooled['neighbor']['null_brier']:.5f}。融合相对纯邻居预测的 Brier 变化为 {local_improvement:+.1f}%，邻居/本地/融合的 Brier skill score 分别为 {pooled['neighbor']['skill']:.3f}/{pooled['local']['skill']:.3f}/{pooled['age_blend']['skill']:.3f}。按延迟和消息年龄分层的误差、事件率及基准分数见[预测误差表](forecast_brier_by_delay.csv)及[完整记录](forecast_brier_summary.csv)。这些是在年龄融合策略所产生轨迹上的描述性比较，不能视作相同状态下三个预测器的独立测试集。",
        "",
        "## 闭环对照",
        "NY 196路口、15,841条需求、3600秒、600秒热身、五种消息延迟、三个种子。15组仿真和独立复核均通过。完成行程越多越好，连续回溢车道·秒越少越好。",
        "",
        "|方案|完成行程均值↑|连续回溢（车道·秒）↓|停驶时间P95（秒）↓|最大需求红灯时间均值（秒）↓|道路停驶+入口排队均值↓|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        x = overall[method]
        text.append(f"|{LABEL[method]}|{x['completed']:.1f}|{x['spill']:.1f}|{x['p95']:.1f}|{x['max_red']:.1f}|{x['stopped_buffer']:.1f}|")
    text += [
        "",
        f"相对实验012，年龄融合平均变化为完成行程 {cand['completed']-prior['completed']:+.1f} 辆、连续回溢 {cand['spill']-prior['spill']:+.1f} 车道·秒。相对B2变化为完成行程 {cand['completed']-overall['B2']['completed']:+.1f} 辆、连续回溢 {cand['spill']-overall['B2']['spill']:+.1f} 车道·秒。应结合分延迟结果判断，不能只看总体均值。",
        "分延迟配对结果显示，D0与实验012完全一致（新消息权重为1）；D5、D10和随机0–10秒条件下，完程量和回溢均较实验012改善；D30条件下则变差。与B2相比，整体完程量略高，但回溢明显更多；只有D5在三粒度种子上同时多完成车辆且减少回溢。分延迟配对详见CSV。",
        "",
        "![不同延迟下的完程车辆与连续回溢](control_comparison.png)",
        "",
        "逐种子配对差异见[配对表](paired_differences.csv)，控制均值见[汇总表](control_summary.csv)。",
        "",
        "## 结论边界",
        f"目标事件较少，不能只看原始 Brier 值；上面同时报告了按事件发生率计算的常数基准与 Brier skill score。融合模型原始 Brier 比邻居模型高约 {local_improvement:.1f}%，但控制收益在D5、D10和随机延迟下有所提升，D30下退化。预测误差与闭环信号控制收益并非一一对应，单一年龄半衰期也不能覆盖所有延迟。只有三个种子，暂不作显著性结论；需要增加种子，并在独立需求上复核年龄衰减规则。",
        "",
        "核验状态：[evaluation/verification.json](evaluation/verification.json)。协议：[实验013协议](../../../docs/experiment_013_protocol.md)。",
    ]
    (RUN / "report.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    print(json.dumps({"overall": overall, "pooled_brier": pooled,
                      "brier_relative_change_pct": local_improvement}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

