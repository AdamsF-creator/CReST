"""Audit the sampling frame, compute design-weighted estimates, and report experiment 004."""
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from analyze_delay_harm import CAP, CITIES, GROUPS, OUTPUT, PREVIOUS, ROOT, SEEDS, load, save

NAMES = dict(growing="增长", stable="稳定", clearing="消散")


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def stream_hash(path):
    h = hashlib.sha256()
    with gzip.open(path, "rb") as file:
        for block in iter(lambda: file.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    strata, outcomes, traces = [], [], []
    jinan = Path("results/experiment_002") / Path(load(PREVIOUS/"provenance.json")["jinan"]).name
    for city in CITIES:
        for seed in SEEDS:
            case = OUTPUT / f"{city}_{seed}"
            rows = read(case/"replays.csv")
            sample = read(case/"sample.csv")
            audit = load(case/"verified.json")
            assert len({r["rank"] for r in rows}) == len(rows) == len(sample) == audit["sampled"]
            assert {r["rank"] for r in rows} == {r["rank"] for r in sample}
            assert audit["verified_seconds"] == 35*len(rows)
            source = (ROOT/jinan if city == "Jinan" else PREVIOUS/city) / "cases" / f"original_seed{seed}_MP_D10"
            traces.append(dict(city=city, seed=seed, decisions=stream_hash(source/"decisions.csv.gz"),
                               network=stream_hash(source/"network.csv.gz")))
            for r in read(case/"strata.csv"):
                g = r["group"]
                total, changed, k = (int(r[f]) for f in ("eligible","disagreements","sampled"))
                subset = [e for e in rows if e["group"] == g]
                assert k == len(subset) == min(changed,CAP) and changed <= total
                differences = [int(e["old_minus_timely"]) for e in subset]
                weight = changed/k if k else 0
                for e in subset:
                    assert int(e["old_queue_seconds"]) - int(e["timely_queue_seconds"]) == int(e["old_minus_timely"])
                    outcomes.append(dict(**e, inclusion_probability=k/changed))
                signs = Counter((d>0)-(d<0) for d in differences)
                strata.append(dict(city=city, seed=seed, group=g, decisions=total, mixed=int(r["mixed"]),
                    changed=changed, sampled=k, harmful=signs[1], beneficial=signs[-1], equal=signs[0],
                    estimated_harm=signs[1]*weight, signed_total=sum(differences)*weight,
                    positive_total=sum(max(0,d) for d in differences)*weight))
    # Previously verified events provide a separate implementation check where samples coincide.
    old = {(r["scenario"],int(r["time"]),r["intersection"]):-int(r["target_detector_queued_vehicle_seconds"])
           for r in read(PREVIOUS/"replay_consequences.csv") if r["delay"] == "10"}
    matched = 0
    for e in outcomes:
        key = (e["city"],int(e["t"]),e["node"])
        if int(e["seed"]) == 11 and key in old:
            assert int(e["old_minus_timely"]) == old[key], key
            matched += 1
    save(OUTPUT/"events.csv",outcomes)
    save(OUTPUT/"trajectory_hashes.csv",traces)
    metrics = []
    def summarize(city,seed,g,records):
        sums = Counter()
        for r in records:
            sums.update({k:v for k,v in r.items() if k not in ("city","seed","group")})
        def divide(n,d):
            return sums[n]/sums[d] if sums[d] else None
        # Conservative Hoeffding bound for independent uniform samples without replacement.
        # Fully enumerated strata have no sampling uncertainty.
        scale = math.sqrt(math.log(40)/2 * sum(r["changed"]**2 / r["sampled"]
                            for r in records if 0 < r["sampled"] < r["changed"]))
        def bound(sign):
            if not sums["changed"]:
                return None
            return max(0, min(1, (sums["estimated_harm"] + sign*scale)/sums["changed"]))
        return dict(city=city,seed=seed,group=g,**sums,disagreement_rate=divide("changed","decisions"),
                    estimated_harm_given_disagreement=divide("estimated_harm","changed"),
                    sampling_lower_95=bound(-1), sampling_upper_95=bound(1),
                    estimated_harm_per_decision=divide("estimated_harm","decisions"),
                    mean_signed_loss_per_disagreement=divide("signed_total","changed"),
                    mean_signed_loss_per_decision=divide("signed_total","decisions"),
                    mean_loss_when_harmful=divide("positive_total","estimated_harm"))
    for g in GROUPS:
        subset = [r for r in strata if r["group"] == g]
        metrics.append(summarize("ALL","ALL",g,subset))
        for c in CITIES:
            by_city = [r for r in subset if r["city"] == c]
            metrics.append(summarize(c,"ALL",g,by_city))
            for r in by_city:
                metrics.append(summarize(c,r["seed"],g,[r]))
    save(OUTPUT/"weighted_results.csv",metrics)
    all_rows = [r for r in metrics if r["city"]=="ALL"]
    def pct(x):
        return "—" if x is None else f"{x:.2%}"
    def num(x):
        return "—" if x is None else f"{x:+.1f}"
    verified = sum(r["sampled"] for r in all_rows)
    total = sum(r["decisions"] for r in all_rows)
    changed = sum(r["changed"] for r in all_rows)
    report = [
        "# 贡献一补实验 · 哪类滞后消息会使路口多排车",
        "",
        f"固定邻居消息滞后 10 秒，在三地四个需求场景、三个种子的 MP 记录中分析了 {total:,} 个路口决策，其中 {changed:,} 个在换用及时消息后会改选相位。按预先固定的规则抽取 {verified} 个分歧，分别执行两种选灯方案，观察接下来 35 秒的结果。",
        "",
        "## 1. 三类交通状态的结果",
        "",
        "从固定出口集合中取队列变化绝对值最大的一条路。队列比十秒前多至少两辆归为增长，少至少两辆归为消散，其余归为稳定。表中“有害”指旧动作使目标路口进口检测区累计排队增加。1 辆车多停 10 秒记作 10 车·秒。",
        "",
        "|状态|全部决策|分歧数（分歧率）|实测回放（旧动作更差/更好/持平）|分歧中有害率估计|全部决策中有害率估计|每次分歧平均净损失（车·秒）|有害时平均多排（车·秒）|",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in all_rows:
        report.append(f"|{NAMES[r['group']]}|{r['decisions']:,}|{r['changed']:,}（{pct(r['disagreement_rate'])}）|{r['sampled']}（{r['harmful']}/{r['beneficial']}/{r['equal']}）|{pct(r['estimated_harm_given_disagreement'])}|{pct(r['estimated_harm_per_decision'])}|{num(r['mean_signed_loss_per_disagreement'])}|{num(r['mean_loss_when_harmful'])}|")
    report+=["","分歧率由全部合格决策直接计数。后果指标按各层实际分歧数恢复抽样权重，不能直接用实测例数相除。全部决策包含未改选的决策，这些决策在本对照中的损失为零。净损失为旧动作减及时动作，负值表示旧动作在该窗口平均少排了车。",
             "", "考虑抽样误差，三组“分歧中有害率”的保守 95% 区间分别为"+"、".join(f"{NAMES[r['group']]} {pct(r['sampling_lower_95'])}–{pct(r['sampling_upper_95'])}" for r in all_rows)+"。区间用分层无放回抽样的 Hoeffding 界，全查层的抽样误差为零，仅描述这批仿真决策内部的抽样误差。",
             "","## 2. 同样的状态在四个场景中的表现","","|需求场景|状态|决策数|分歧率|抽查数|分歧中有害率估计|全部决策中有害率估计|每次分歧净损失（车·秒）|","|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in CITIES:
        for r in (r for r in metrics if r["city"]==c and r["seed"]=="ALL"):
            report.append(f"|{c}|{NAMES[r['group']]}|{r['decisions']}|{pct(r['disagreement_rate'])}|{r['sampled']}|{pct(r['estimated_harm_given_disagreement'])}|{pct(r['estimated_harm_per_decision'])}|{num(r['mean_signed_loss_per_disagreement'])}|")
    # Trace one interpretable observed mechanism back to packets, topology and both branches.
    ex = next(e for e in outcomes if (e["city"],e["seed"],e["t"],e["node"]) ==
              ("NY_double","11","1330","intersection_2_14"))
    folder = PREVIOUS / ex["city"]
    node = next(n for n in load(folder/"data/roadnet.json")["intersections"] if n["id"] == ex["node"])
    with gzip.open(folder/"cases/original_seed11_MP_D10/decisions.csv.gz","rt",newline="") as f:
        dec = next(d for d in csv.DictReader(f) if d["intersection"] == ex["node"] and d["time_s"] == ex["t"])
    packet = next(o["message"] for o in json.loads(dec["input_json"])["outgoing"] if o["road"]==ex["road"])
    def serves(phase):
        links = [node["roadLinks"][i] for i in node["trafficLight"]["lightphases"][int(phase)]["availableRoadLinks"]]
        return any(link["type"]!="turn_right" and link["endRoad"]==ex["road"] for link in links)
    assert serves(ex["phase_timely"]) and not serves(ex["phase_old"])
    before = sum(packet["detector_queues"])
    report += ["", "**怎样理解这个差别。** 四个需求场景中，队列稳定时，每次决策因旧消息多排车的估计概率都低于队列增长时。消散组出现在纽约两档需求中，两档里它的有害放行概率都最高。这里的增长或消散指固定出口集合中变化最大的一条路；不能据此断言济南或杭州的所有道路都没有队列变短。",
        "",f"**一个可复核的漏放案例。** 纽约 double，种子 11，{ex['node']} 在第 {ex['t']} 秒面临选灯。{ex['road']} 的消息采于第 {packet['sampled_at']} 秒，当时有 {before} 辆车排队，此刻已降至 {before+int(ex['delta'])} 辆。旧消息使 MP 从相位 {dec['phase_before']} 改选相位 {ex['phase_old']}；及时消息让它选择相位 {ex['phase_timely']}，继续服务通向这条道路的受控流向。未来 35 秒，两种动作的本地累计排队分别为 {ex['old_queue_seconds']} 和 {ex['timely_queue_seconds']} 车·秒。前者多排 {ex['old_minus_timely']} 车·秒。两条分支连同切相过渡的影响一起测量。本例说明一种具体机制，各类事件的发生频率以表中加权估计为准。"]
    unique = {c:len({(r['decisions'],r['network']) for r in traces if r['city']==c}) for c in CITIES}
    trace_key = {(r["city"],r["seed"]):(r["decisions"],r["network"]) for r in traces}
    distinct = defaultdict(set)
    for e in outcomes:
        distinct[(e["city"],trace_key[e["city"],int(e["seed"])],e["t"],e["node"])].add(int(e["old_minus_timely"]))
    repeated_differences = sum(len(ds)>1 for ds in distinct.values())
    report += ["", "## 3. 如何核验和解释", "",
        f"- 每例将原动作从同一快照再跑一次，逐秒核对原始检测记录，累计 {verified*35:,} 个本地队列值通过。与上轮种子 11 的 10 秒案例重叠 {matched} 例，重叠例的车·秒差逐例一致。",
        "- 对完整决策和全网逐秒记录解压后计算 SHA-256；各场景三个种子中不同的记录组合数为 "+ "、".join(f"{c} {unique[c]} 组" for c in CITIES)+"。相同轨迹上的不同随机抽样可增加被检查的事件数，但不能当成新的交通过程。",
        f"- 按场景、上述轨迹指纹、时刻、路口合并，{verified} 个分支对照对应 {len(distinct)} 个不同事件位置。重复位置中车·秒差不一致的有 {repeated_differences} 个。分母与权重均保留原运行口径。",
        "- 分组使用研究者事后获得的下游真值。结果只适用于指定控制器、需求、检测区、消息年龄和观察窗口。一个动作使本地少排车，仍可能给另一段道路增加压力。全网完成量、长等待及连续回溢应参照原整小时配对分析。",
        f"- 有 {sum(r['mixed'] for r in all_rows):,} 个决策的出口同时存在明显增长和消散，按最大绝对变化、道路 ID 破同分。汇总按路口决策数计权，因此同时报告每个城市和需求档位。",
        "", "[实验协议](../../docs/experiment_004_protocol.md) · [逐种子及加权总表](weighted_results.csv) · [逐个回放、纳入概率及后果](events.csv) · [逐种子轨迹指纹](trajectory_hashes.csv) · [上一轮全网结果](../experiment_003/cross_city_v1/report.md)",
        "", "在 Ubuntu 的项目目录内运行以下命令可续跑并重新生成总表。回放使用与原实验匹配的 CityFlow 二进制；已核验的场景会跳过。仅重新汇总时运行最后一行即可。", "",
        "```bash", "cd /mnt/e/project/traffic/my_paper",
        "/home/seekr/venvs/traffic-rl-tf28/bin/python -B scripts/analyze_delay_harm.py --workers 3",
        "python3 -B scripts/report_delay_harm.py", "```"]
    (OUTPUT/"report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print(total,changed,verified,matched,unique)


if __name__=="__main__":
    main()
