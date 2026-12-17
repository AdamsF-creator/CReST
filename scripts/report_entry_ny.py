"""Exp009: paired traffic outcomes, causal-input replay, and entrance risk evaluation."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import csv
import gzip
import hashlib
import json
import re
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from delayed_tsc.core import Message, Outgoing, View
from delayed_tsc.entry_receiving import context, risk_curves, lane_rollout
from delayed_tsc.receiving import departure_curves, rollout, select
from report_ny_receiving import clock_hash

RUN = ROOT / "results/experiment_009/entry_ny_v1"
OLD = ROOT / "results/experiment_008/ny_receiving_v2"
NEW = RUN / "evaluation"
KINDS = ("old_b2", "entry_static", "entry_local", "entry_future")
DELAYS = ("D0", "D5", "D10", "D30", "R0_10")
METRICS = ("completed_vehicles", "all_observed_vehicle_stopped_p95_s", "mean_road_stopped_after_warmup",
           "continuous_spillback_lane_seconds", "entry_buffer_at_end", "max_demanded_red_s",
           "mean_stopped_plus_buffer_after_warmup", "system_vehicle_seconds_after_warmup")
SAMPLE_TIMES = set(range(630, 3501, 175))


def rows(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def write(path, data):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def env():
    os.environ.update(CREST_GRU_MODEL=str(OLD / "learning/current/model"),
        CREST_FUTURE_MODEL=str(OLD / "learning/future/model"), ENTRY_CONTEXT=str(RUN / "context.json"),
        ENTRY_LOCAL_MODEL=str(RUN / "models/local"), ENTRY_FULL_MODEL=str(RUN / "models/full"))


def topology():
    cfg = json.loads((NEW / "config.json").read_bytes())
    net = json.loads(Path(cfg["source_roadnet"]).read_bytes())
    nodes = {n["id"]: n for n in net["intersections"]}
    internal = [r["id"] for r in net["roads"] if not nodes[r["startIntersection"]]["virtual"] and not nodes[r["endIntersection"]]["virtual"]]
    sampled_roads = set(sorted(internal, key=lambda r: hashlib.sha256(("entry-pred-v1/"+r).encode()).hexdigest())[:64])
    sampled_nodes = set(sorted((n for n in nodes if not nodes[n]["virtual"]),
                              key=lambda n: hashlib.sha256(("entry-action-v1/"+n).encode()).hexdigest())[:32])
    moves = {}
    for node in nodes.values():
        if node["virtual"]:
            continue
        moves[node["id"]] = {p: tuple(sorted({(f"{link['startRoad']}_{ll['startLaneIndex']}", link["endRoad"])
            for idx in node["trafficLight"]["lightphases"][p]["availableRoadLinks"]
            for link in [node["roadLinks"][idx]] if link["type"] != "turn_right" for ll in link["laneLinks"]}))
            for p in range(1,5)}
    return sampled_roads, sampled_nodes, moves


def view_from(raw):
    items = []
    for item in raw["outgoing"]:
        item = dict(item)
        for field in ("message", "previous_message"):
            if item[field]:
                item[field] = Message(**item[field])
        items.append(Outgoing(**item))
    return View(raw["time"], raw["intersection"], raw["phase"], raw["phase_elapsed"],
                tuple(tuple(q) for q in raw["queues"]), tuple(items), tuple(tuple(b) for b in raw["background"]))


def case_analysis(row):
    env()
    case = NEW / "cases" / f"original_seed{row['seed']}_{row['name']}"
    cache = case / "entry_analysis.json"
    if cache.exists():
        return json.loads(cache.read_bytes())
    sampled_roads, sampled_nodes, moves = topology()
    calibration = context(os.environ["ENTRY_CONTEXT"])
    audits = {(int(r["time_s"]),r["intersection"]): json.loads(r["audit_json"])
        for r in rows(case / "receiving_audit.csv.gz") if int(r["time_s"]) >= 600 and
        (int(r["time_s"]) in SAMPLE_TIMES or (row["kind"] == "entry_future" and r["intersection"] in sampled_nodes))}
    actual = {road: np.zeros((3600,3),dtype=bool) for road in sampled_roads}
    for r in rows(case / "detector_audit.csv.gz"):
        if r["road"] in sampled_roads:
            actual[r["road"]][int(r["time_s"])] = [any(p<=20 for p in ps) for ps in json.loads(r["lane_stopped_positions"])]
    totals = defaultdict(float)
    group = {k: defaultdict(float) for k in ("all","initial_blocked","initial_clear")}
    for decision in rows(case / "decisions.csv.gz"):
        t = int(decision["time_s"])
        node = decision["intersection"]
        prediction_sample = t in SAMPLE_TIMES
        action_sample = t >= 600 and node in sampled_nodes and row["kind"] == "entry_future"
        if not prediction_sample and not action_sample:
            continue
        raw = json.loads(decision["input_json"])
        audit = audits[t,node]
        if prediction_sample:
            for item in raw["outgoing"]:
                road = item["road"]
                if road not in sampled_roads:
                    continue
                current = np.asarray(item["entrance_lane_queues"]) > 0
                assert np.array_equal(current,actual[road][t])
                anchors = np.asarray(audit["risk_anchors"][road])
                for lane in range(3):
                    curve = np.interp(np.arange(1,36),[0,5,10,20,35],[float(current[lane]),*anchors[:,lane]])
                    future = actual[road][t+1:t+36,lane].astype(float)
                    groups = ("all", "initial_blocked" if current[lane] else "initial_clear")
                    for g in groups:
                        group[g]["windows"] += 1
                        group[g]["blocked_duration_absolute_error"] += abs(curve.sum()-future.sum())
                        for idx,h in enumerate((5,10,20,35)):
                            y = future[h-1]
                            p = float(anchors[idx,lane])
                            group[g]["samples"] += 1
                            group[g]["squared_error"] += (p-y)**2
                            group[g]["persistence_squared_error"] += (float(current[lane])-y)**2
                    if current[lane]:
                        true_free = np.flatnonzero(future==0)
                        pred_free = np.flatnonzero(curve<.5)
                        observed_release = int(true_free[0]+1) if len(true_free) else 36
                        predicted_release = int(pred_free[0]+1) if len(pred_free) else 36
                        totals["release_windows"] += 1
                        totals["capped_release_time_absolute_error"] += abs(observed_release-predicted_release)
                        totals["false_predicted_release"] += not len(true_free) and bool(len(pred_free))
        if action_sample:
            view = view_from(raw)
            counts = audit["estimated_counts"]
            road_curves = departure_curves(view,counts)
            choices = {}
            for controller in ("entry_static","entry_local"):
                risks = risk_curves(view,controller,calibration)
                scores = {p:lane_rollout(view,links,counts,road_curves,risks,p,calibration["routing"])["score"]
                          for p,links in moves[node].items()}
                choices[controller] = select(view,moves[node],scores)
            old_scores = {p:rollout(view,links,counts,road_curves,p)["score"] for p,links in moves[node].items()}
            totals["action_samples"] += 1
            totals["full_changes_vs_static"] += int(decision["action"]) != choices["entry_static"]
            totals["full_changes_vs_local"] += int(decision["action"]) != choices["entry_local"]
            totals["full_changes_vs_old_road"] += int(decision["action"]) != select(view,moves[node],old_scores)
    groups = {}
    for g,d in group.items():
        groups[g] = dict(samples=int(d["samples"]), windows=int(d["windows"]),
            brier=d["squared_error"]/d["samples"] if d["samples"] else None,
            persistence_brier=d["persistence_squared_error"]/d["samples"] if d["samples"] else None,
            blocked_duration_mae_s=d["blocked_duration_absolute_error"]/d["windows"] if d["windows"] else None)
    with gzip.open(case / "network.csv.gz","rb") as file:
        network_sha256 = hashlib.sha256(file.read()).hexdigest()
    result = dict(kind=row["kind"], seed=row["seed"], condition=row["condition"], groups=groups,
        actions=dict(totals),network_sha256=network_sha256)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(result),encoding="utf-8")
    tmp.replace(cache)
    return result


def main():
    env()
    verify = json.loads((NEW / "verification.json").read_bytes())
    assert verify["status"] == "VERIFIED" and verify["verified_cases"] == 45
    if (RUN/"verification_routing.json").exists():
        assert json.loads((RUN/"verification_routing.json").read_bytes())["status"] == "RESTORED"
    if (NEW/"verification_revision_summary.json").exists():
        assert json.loads((NEW/"verification_revision_summary.json").read_bytes())["status"] == "VERIFIED"
    code_hashes=json.loads((RUN/"code_sha256.json").read_bytes())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h and
               hashlib.sha256((RUN/"code"/p).read_bytes()).hexdigest()==h for p,h in code_hashes.items())
    assert json.loads((RUN / "bridge/bridge_verification.json").read_bytes())["status"] == "VERIFIED"
    assert json.loads((OLD / "evaluation/verification.json").read_bytes())["status"] == "VERIFIED"
    frozen = json.loads((RUN / "frozen_models.json").read_bytes())
    for variable in ("CREST_GRU_MODEL","CREST_FUTURE_MODEL","ENTRY_LOCAL_MODEL","ENTRY_FULL_MODEL"):
        for name,digest in frozen[variable].items():
            assert hashlib.sha256((Path(os.environ[variable])/name).read_bytes()).hexdigest() == digest
    assert hashlib.sha256((RUN / "context.json").read_bytes()).hexdigest() == frozen["ENTRY_CONTEXT"]
    clocks = []
    for seed in ("11","42","1024"):
        reference = clock_hash(OLD/"evaluation/cases"/f"original_seed{seed}_future_R0_10")
        for kind in ("static","local","future"):
            assert clock_hash(NEW/"cases"/f"original_seed{seed}_{kind}_R0_10") == reference
        clocks.append(dict(seed=seed,clock_sha256=reference))
    summaries = []
    for source in (OLD / "evaluation", NEW):
        for row in rows(source / "summary.csv"):
            if source != NEW and row["controller"] != "receive_future":
                continue
            row["kind"] = "old_b2" if source != NEW else row["controller"]
            row["condition"] = re.search(r"(R0_10|D0|D5|D10|D30)$",row["name"])[0]
            row["source"] = str(source.relative_to(ROOT))
            case = source/"cases"/f"original_seed{row['seed']}_{row['name']}"
            network = [r for r in rows(case/"network.csv.gz") if int(r["time_s"])>600]
            row["mean_stopped_plus_buffer_after_warmup"] = mean(int(r["road_stopped"])+int(r["entry_buffer"]) for r in network)
            row["system_vehicle_seconds_after_warmup"] = sum(int(r["active"])+int(r["entry_buffer"]) for r in network)
            summaries.append(row)
    assert len(summaries) == 60
    write(RUN / "combined_summary.csv",summaries)
    lookup = {(r["seed"],r["kind"],r["condition"]):r for r in summaries}
    grouped = defaultdict(list)
    for row in summaries:
        grouped[row["kind"],row["condition"]].append(row)
    effects = []
    for row in summaries:
        if row["kind"] == "old_b2":
            continue
        refs = ("old_b2",) if row["kind"] == "entry_static" else (("old_b2","entry_static") if row["kind"] == "entry_local" else KINDS[:3])
        for reference in refs:
            baseline = lookup[row["seed"],reference,row["condition"]]
            effects.append(dict(seed=row["seed"],kind=row["kind"],condition=row["condition"],reference=reference,
                                **{k:float(row[k])-float(baseline[k]) for k in METRICS}))
    write(RUN / "paired_control_differences.csv",effects)
    own_d0 = []
    for row in summaries:
        if row["condition"] != "D0":
            baseline = lookup[row["seed"],row["kind"],"D0"]
            own_d0.append(dict(seed=row["seed"],kind=row["kind"],condition=row["condition"],
                **{k:float(row[k])-float(baseline[k]) for k in METRICS}))
    write(RUN / "own_D0_delay_effects.csv",own_d0)
    analyses = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(case_analysis,row):row for row in summaries if row["kind"] != "old_b2"}
        for future in as_completed(jobs):
            analyses.append(future.result())
            print("ANALYZED",len(analyses),"/45",jobs[future]["kind"],jobs[future]["seed"],jobs[future]["condition"],flush=True)
    prediction_rows = [dict(kind=a["kind"],seed=a["seed"],condition=a["condition"],group=g,**d)
                       for a in analyses for g,d in a["groups"].items()]
    write(RUN / "entrance_prediction_errors.csv",prediction_rows)
    fingerprints=[]
    for row in summaries:
        if row["kind"]=="old_b2":
            case=OLD/"evaluation/cases"/f"original_seed{row['seed']}_{row['name']}"
            with gzip.open(case/"network.csv.gz","rb") as file:
                digest=hashlib.sha256(file.read()).hexdigest()
        else:
            digest=next(a["network_sha256"] for a in analyses if
                (a["kind"],a["seed"],a["condition"])==(row["kind"],row["seed"],row["condition"]))
        fingerprints.append(dict(kind=row["kind"],seed=row["seed"],condition=row["condition"],network_sha256=digest))
    write(RUN/"trajectory_fingerprints.csv",fingerprints)
    unique_counts={kind+"/"+d:len({r["network_sha256"] for r in fingerprints if r["kind"]==kind and r["condition"]==d})
                   for kind in KINDS for d in DELAYS}
    action_fields = ("action_samples","full_changes_vs_static","full_changes_vs_local","full_changes_vs_old_road",
                     "release_windows","capped_release_time_absolute_error","false_predicted_release")
    actions = [dict(kind=a["kind"],seed=a["seed"],condition=a["condition"],**{k:a["actions"].get(k,0) for k in action_fields})
               for a in analyses if a["kind"] == "entry_future"]
    write(RUN / "same_input_action_replay.csv",actions)
    text = ["## Material Passport", "", "- Origin Skill: academic-research-suite / experiment-agent", "- Origin Mode: run",
        "- Origin Date: 2026-12-11", "- Verification Status: VERIFIED（独立日志复算；不是现实部署验证）", "- Version Label: exp009_entry_ny_v1", "",
        "# 车道入口接收与堵塞解除预测：纽约高需求对照", "",
        "## 1. 这轮改了什么", "",
        "旧方案看到任意入口车道堵住，就给整路限流；预测器只估计整路以后能腾出多少空位。本轮分别估计每条接收车道能接收多少车，以及未来35秒是否还会堵住。细化的是入口接收率，尚未恢复不可见的整条车道储车分布；整路储车预算仍沿用旧模型。相位仍是安全相位表中的选择，仿真器控制交通微观行为，预测器不能读取未来真值。", "",
        "旧B2的15组从实验008复用，另做一组完整兼容性重跑，逐秒物理轨迹与旧结果相同。新增entry_static、entry_local、entry_future各15组，共45组，全部独立核验；六组140秒接口验收不计性能结果。", "",
        "entry_static保持每条入口车道当前状态；entry_local用本地入口当前、10/20秒历史预测变化；entry_future进一步使用邻居消息和时间戳。三者共享旧版整路车数补偿及车辆群驶出预测，因此local只是入口预测器的输入消融，不能称作完全无邻居信息控制。", "",
        "路网和15841条需求、三种子、五种延迟、3600秒时长和600秒热身均保持不变。接收车道份额仅用六份训练需求估计，阻塞份额不自动转移到其他车道；两个预测器在独立验证轨迹锁定后再正式运行。训练/验证是共享原路线模板的不同重采样实现，不是独立真实交通日。本轮为监督预测+显式配时试算，没有强化学习训练。", "",
        "## 2. 交通结果", "",
        "以下为三个仿真种子的均值。停驶P95累计600–3600秒车辆停驶时间，包含未完成车辆，但未进入路网的缓冲等待未完整计入该停驶计数，不能独立用它代表所有人的等待。回溢按原独立空间连续排队判据，车道·秒为每秒回溢车道数的累加。", "",
        "|延迟|方法|完成车辆|停驶P95（秒）|平均停驶车辆|连续回溢（车道·秒）|期末入口缓冲|", "|---|---|---:|---:|---:|---:|---:|"]
    for condition in DELAYS:
        for kind in KINDS:
            vals = [mean(float(r[k]) for r in grouped[kind,condition]) for k in METRICS[:5]]
            text.append(f"|{condition}|{kind}|"+"|".join(f"{v:.2f}" for v in vals)+"|")
    text += ["", "![四类方案交通结果](figures/control_comparison.png)", ""]
    text += ["", "**入口等待的补充核对。** 发现上述P95口径局限后，统一为全部新旧方法增加两项描述性指标：道路停驶车辆数加入口缓冲车辆数的时间均值，以及固定窗口内系统未完成车辆的累计车辆秒（包含移动和入口等待，越低越好）。它们不是完整行程ATT，亦不用于重新选模型或调参；补充决定记录在analysis_amendment.json。", "",
             "|延迟|方法|平均停驶及入口缓冲车辆|系统累计车辆秒|", "|---|---|---:|---:|"]
    for condition in DELAYS:
        for kind in KINDS:
            sub = grouped[kind,condition]
            text.append(f"|{condition}|{kind}|{mean(float(r[METRICS[6]]) for r in sub):.2f}|{mean(float(r[METRICS[7]]) for r in sub):.2f}|")
    text += ["", "## 3. 未来预测有没有独立收益", "",
        "下面均为full邻居增强方案减去同种子同延迟的对照。完成量正数较好，其他列负数较好。既看相对当前状态的收益，也看相对本地历史预测的增量，避免把车道改模收益误当成邻居预测收益。", "",
        "|延迟|对照|完成量差|停驶P95差（秒）|平均停驶车辆差|回溢差（车道·秒）|", "|---|---|---:|---:|---:|---:|"]
    for condition in DELAYS:
        for reference in KINDS[:3]:
            sub = [r for r in effects if r["kind"] == "entry_future" and r["condition"] == condition and r["reference"] == reference]
            text.append(f"|{condition}|{reference}|"+"|".join(f"{mean(r[k] for r in sub):+.2f}" for k in METRICS[:4])+"|")
    text += ["", "## 4. 预测是否真的改变选择", "",
        "预先哈希选择32个路口，热身后每次决策在full自身的完全相同输入上，撤去入口预测或仅保留本地历史预测重新评分。该回放只判断机制是否生效，不代表另一个闭环的真实反事实结果。", "",
        "|延迟|抽样决策数|相对static改选|相对local改选|相对旧整路评分改选|", "|---|---:|---:|---:|---:|"]
    for condition in DELAYS:
        sub = [r for r in actions if r["condition"] == condition]
        text.append(f"|{condition}|"+"|".join(str(int(sum(r.get(k,0) for r in sub))) for k in
                    ("action_samples","full_changes_vs_static","full_changes_vs_local","full_changes_vs_old_road"))+"|")
    text += ["", "## 5. 入口预测质量", "",
        "**先看独立验证轨迹。** 下表来自锁定模型的元数据，未使用正式控制结果选择。训练与验证按需求实现分开，但共享原路线模板。这里评价原始网络预测；后续闭环表评价实际用于控制的风险曲线，包含前5秒保持当前观测的规则，不能混为同一组样本或同一后处理。", "",
        "|入口预测器|验证整体Brier|验证当前已堵Brier|验证当前畅通Brier|已堵持久假设Brier|", "|---|---:|---:|---:|---:|"]
    for kind in ("local","full"):
        model = json.loads((RUN/"models"/kind/"model.json").read_bytes())
        m = model["metrics"]
        text.append(f"|{kind}|{m['all']['brier']:.5f}|{m['initial_blocked']['brier']:.5f}|{m['initial_clear']['brier']:.5f}|{m['initial_blocked']['persistence_brier']:.5f}|")
    text += ["", "**再看正式闭环轨迹。**",
        "固定哈希选择64条内路，630秒起每175秒取样，比较各自真实闭环轨迹。Brier为受阻概率与实际受阻0/1标签之差的平方均值，越低越好；预测堵塞秒数是未来35秒风险积分，与实际堵塞秒数比较。总体与当前已堵住样本分开，避免大量畅通样本掩盖误判。不同方法闭环的样本状态会变化，误差差异不等于同状态的纯预测器比较；独立验证集结果另保存在模型元数据。", "",
        "|方法|全部Brier|自身轨迹持久假设Brier|当前已堵Brier|自身已堵持久假设Brier|已堵持续秒数MAE|", "|---|---:|---:|---:|---:|---:|"]
    for kind in KINDS[1:]:
        selected = [r for r in prediction_rows if r["kind"] == kind]
        def weighted(g,key,n):
            valid = [r for r in selected if r["group"] == g and r[key] is not None]
            return sum(r[key]*r[n] for r in valid)/sum(r[n] for r in valid)
        text.append(f"|{kind}|{weighted('all','brier','samples'):.5f}|{weighted('all','persistence_brier','samples'):.5f}|{weighted('initial_blocked','brier','samples'):.5f}|{weighted('initial_blocked','persistence_brier','samples'):.5f}|{weighted('initial_blocked','blocked_duration_mae_s','windows'):.3f}|")
    text += ["", "**邻居增强版逐延迟诊断。** 误报解除指实际未来35秒一直有入口停驶车辆，但预测曲线曾低于0.5。分母为所有当前已堵窗口，不是假阳性条件概率；重复种子的相同事件不视作独立样本。", "",
             "|延迟|已堵窗口|Brier|自身持久假设Brier|截断首次解除时间MAE（秒）|误报解除窗口数|", "|---|---:|---:|---:|---:|---:|"]
    for condition in DELAYS:
        sub=[r for r in prediction_rows if r["kind"]=="entry_future" and r["condition"]==condition and r["group"]=="initial_blocked"]
        events=[r for r in actions if r["condition"]==condition]
        n=sum(r["samples"] for r in sub)
        windows=sum(r["release_windows"] for r in events)
        text.append(f"|{condition}|{int(windows)}|{sum(r['brier']*r['samples'] for r in sub)/n:.5f}|{sum(r['persistence_brier']*r['samples'] for r in sub)/n:.5f}|{sum(r['capped_release_time_absolute_error'] for r in events)/windows:.3f}|{int(sum(r['false_predicted_release'] for r in events))}|")
    text += ["", "入口风险不是单调生存概率，可能解除后再次堵住。first-release字段只是风险首次低于0.5与实际首次畅通时刻的补充诊断，35秒未解除统一截到36，不当作严格的解除时间分布估计。", "",
        "## 6. 解释边界", "",
        "三种子共享固定需求，不是三个独立交通日。本需求已用于开发，不能把本轮当最终盲测，也不能以大量路口决策或窗口数量充当独立样本做显著性检验。固定车道份额是流体近似，不读取车辆未来路径，尚未建模逐车FIFO。未来受阻风险来自历史行为策略，并未完整模拟各候选动作对后续堵塞的反作用；合法相位保证与预测接收能力近似应分开理解。", "",
        "预测标签是20米入口检测区是否出现停驶车辆，属于受阻警示代理，并不等于该车道完全无法收车。每秒0.5辆与受阻时10%的接收率关系是本轮固定近似，尚未用真实可接收车辆数标定；不能将较低Brier直接解读成接收能力物理模型已经准确。", "",
        "有需求未获服务时钟在该车道变绿时归零，即使下游受阻、车辆未真正驶出也会归零。因此它衡量的是绿灯机会，不能当作逐车等待上界或流向实际通过的公平保证。", "",
        "当前误差下降只能说明预测数值更贴近标签；需要同时观察改选、完成量、长停驶、回溢和公平时钟，才能说明是否转成控制收益。保留退化结果，不事后选择有利延迟。后续应在未用于开发的需求或城市验证。三种新方案与旧B2的随机消息时间表逐条哈希一致，排除通信时刻不一致造成的对照偏差。", "",
        "**核验口径修订。** 旧适配器的辅助reference_action在智能体串行更新过程中计算，部分较早智能体已经进入过渡相位；原核验器误按全部相位更新前重构，导致该辅助断言失败。修订版按记录中的实际更新顺序重构，保留所有断言；64种三智能体动作组合与直接顺序模拟一致。控制代码、策略输入、原始日志和交通结果均未修改，失败日志与原核验清单保留。主结论不使用该辅助参考分歧率，而用完整交通结果和第4节同状态策略回放；reference_action不能当严格同步的D0 oracle。详见verification_revision.json及evaluation/verification_revision_summary.json。", "",
        "[协议](../../../docs/experiment_009_protocol.md) · [60组汇总](combined_summary.csv) · [逐种子配对](paired_control_differences.csv) · [自身D0变化](own_D0_delay_effects.csv) · [入口预测](entrance_prediction_errors.csv) · [同状态回放](same_input_action_replay.csv) · [45组核验](evaluation/verification.json) · [旧基准桥接](bridge/bridge_verification.json)"]
    # A measured overview; do not claim stability from the aggregate alone.
    gains = {}
    for ref in ("entry_static","entry_local","old_b2"):
        by_delay = []
        for condition in DELAYS:
            sub = [r for r in effects if r["kind"] == "entry_future" and r["reference"] == ref and r["condition"] == condition]
            by_delay.append({k:mean(r[k] for r in sub) for k in METRICS})
        gains[ref] = dict(nonworse_completed_conditions=sum(d[METRICS[0]]>=0 for d in by_delay),
            nonworse_p95_conditions=sum(d[METRICS[1]]<=0 for d in by_delay),
            jointly_nonworse_conditions=sum(d[METRICS[0]]>=0 and d[METRICS[1]]<=0 and d[METRICS[3]]<=0 for d in by_delay),
            mean_completed_difference=mean(d[METRICS[0]] for d in by_delay),
            mean_p95_difference=mean(d[METRICS[1]] for d in by_delay),
            mean_spillback_difference=mean(d[METRICS[3]] for d in by_delay))
    summary = "**结果概况。** "+"；".join(f"full相对{ref}：五种条件平均完成量{d['mean_completed_difference']:+.1f}辆、停驶P95{d['mean_p95_difference']:+.1f}秒、回溢{d['mean_spillback_difference']:+.1f}车道·秒，三项同时不退步{d['jointly_nonworse_conditions']}/5" for ref,d in gains.items())+"。具体差异与退化条件见下表。"
    verdict = "预测与控制效果需按下面的配对结果分别判断。"
    if gains["entry_static"]["mean_completed_difference"]>0 and gains["entry_static"]["jointly_nonworse_conditions"]==5:
        verdict = "邻居增强预测已产生同框架内的实际控制增量。"
        if gains["old_b2"]["jointly_nonworse_conditions"]<5:
            verdict += "但整套新方案尚未稳定优于旧B2，不能把模块增量当作整体胜出。"
    text[10:10] = ["**主结论：** "+verdict,"",summary, ""]
    (RUN / "report.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    save = dict(status="VERIFIED",cases_new=45,cases_reused=15,bridge=1,gains=gains,message_clocks=clocks,
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),frozen_models=frozen,
        trajectories_per_kind_delay=unique_counts,
        verification_concurrency=dict(primary=6,repair=2,assist_after_all_simulations=2))
    if (RUN/"verification_revision.json").exists():
        save["verification_amendment_sha256"] = hashlib.sha256((RUN/"verification_revision.json").read_bytes()).hexdigest()
    (RUN / "analysis_verification.json").write_text(json.dumps(save,indent=2),encoding="utf-8")
    (RUN / "progress.json").write_text(json.dumps(dict(status="VERIFIED",stage="ANALYSIS_COMPLETED",completed=45,planned=45)))
    brief = ["# 车道入口与堵塞解除预测：纽约实验简报", "", "**"+verdict+"**", "", summary, "",
        "正式场景仍是纽约196个路口、15841条需求，五种延迟和三个种子；45组新增运行、15组旧B2复用、1组兼容性重跑和6组短验收分别记录。",
        "", "本轮将道路限流细化到接收车道，用当前20米检测区及本地历史预测入口是否会继续堵住；邻居增强版额外使用带时间戳的邻居信息。四类对照分别区分车道改模、本地预测和邻居增强的作用。",
        "", "预测器只在独立训练/验证需求上选择检查点，正式需求未改、没有按控制结果调参。当前是监督预测加显式候选相位评分。",
        "", "三个种子共用发车文件，当前需求是开发场景；上述平均不能替代逐条件与逐种子比较。完整表格、预测误差、改选次数、全部退化条件与局限见[详细报告](../results/experiment_009/entry_ny_v1/report.md)。"]
    brief += ["", "## 直观看结果", "", "以下对五种延迟等权汇总，每种延迟再取三个种子均值。完成量越高越好，其余两列越低越好。", "",
              "|方案|平均完成量|平均道路停驶及入口排队车辆|平均连续回溢（车道·秒）|", "|---|---:|---:|---:|"]
    names = dict(old_b2="旧B2",entry_static="车道静态",entry_local="本地历史预测",entry_future="邻居增强预测")
    for kind in KINDS:
        sub = [r for r in summaries if r["kind"]==kind]
        brief.append(f"|{names[kind]}|{mean(float(r[METRICS[0]]) for r in sub):.1f}|{mean(float(r[METRICS[6]]) for r in sub):.2f}|{mean(float(r[METRICS[3]]) for r in sub):.1f}|")
    n = int(sum(r["action_samples"] for r in actions))
    changed = int(sum(r["full_changes_vs_static"] for r in actions))
    brief += ["", f"同输入抽样回放{n:,}次决策中，邻居增强预测相对车道静态改变{changed}次选灯；本轮预测已进入实际决策环节，而非仅降低离线误差。",
              "", "接下来应保留旧方案为强基准，优先校验入口停驶风险与实际接收量之间的关系，以及固定车道份额是否过于保守。当前结果不足以确认哪一个近似单独导致退化，不应直接把这版替换为最终方案。",
              "", "核验过程中修正了辅助参考相位的复算顺序；原失败记录与修订源代码保留，仿真控制和原始结果未改。主结论不用该旧辅助分歧率。"]
    (ROOT / "reports/纽约高需求-车道入口接收与解除预测简报.md").write_text("\n".join(brief)+"\n",encoding="utf-8")
    dest = RUN / "analysis_code"
    dest.mkdir(exist_ok=True)
    analysis_hashes = {}
    for name in ("report_entry_ny.py","preanalyze_entry_ny.py","plot_entry_ny.py","cache_entry_clocks.py",
                 "prepare_entry_verification_v2.py","verify_entry_case_v2.py","repair_entry_verification.py",
                 "route_entry_verification_v2.py","assist_entry_verification_v2.py","status_entry_ny.py"):
        source = ROOT/"scripts"/name
        shutil.copy2(source,dest/name)
        analysis_hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    (RUN/"analysis_code_sha256.json").write_text(json.dumps(analysis_hashes,indent=2),encoding="utf-8")
    print("REPORT",RUN / "report.md",flush=True)


if __name__ == "__main__":
    main()
