"""Predeclared NY receiving ablation analysis; observations never feed controllers."""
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
from delayed_tsc.receiving import rollout, select

RUN = ROOT / "results/experiment_008/ny_receiving_v2"
NEW = RUN / "evaluation"
CONDITIONS = ("D0", "D5", "D10", "D30", "R0_10")
KINDS = ("receive_unlimited", "receive_static", "receive_future")
METRICS = ("completed_vehicles", "all_observed_vehicle_stopped_p95_s",
           "mean_road_stopped_after_warmup", "continuous_spillback_lane_seconds",
           "continuous_spillback_blocked_green_lane_seconds", "entry_buffer_at_end",
           "max_demanded_red_s", "mean_absolute_road_count_error")


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def write(path, data):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def netinfo():
    cfg = json.loads((NEW / "config.json").read_bytes())
    net = json.loads(Path(cfg["source_roadnet"]).read_bytes())
    nodes = {n["id"]: n for n in net["intersections"]}
    roads = [r["id"] for r in net["roads"] if
             not nodes[r["startIntersection"]]["virtual"] and not nodes[r["endIntersection"]]["virtual"]]
    sampled = set(sorted(roads, key=lambda r: hashlib.sha256(("ny-cohort-v1/" + r).encode()).hexdigest())[:64])
    moves, receivers = {}, {}
    for node in nodes.values():
        if node["virtual"]:
            continue
        name = node["id"]
        moves[name] = {}
        for p in range(1, 5):
            links = [node["roadLinks"][i] for i in node["trafficLight"]["lightphases"][p]["availableRoadLinks"]]
            moves[name][p] = tuple(sorted({(f"{link['startRoad']}_{ll['startLaneIndex']}", link["endRoad"])
                                         for link in links if link["type"] != "turn_right" for ll in link["laneLinks"]}))
        for link in node["roadLinks"]:
            for ll in link["laneLinks"]:
                key = name, f"{link['startRoad']}_{ll['startLaneIndex']}", link["endRoad"]
                receivers.setdefault(key, set()).add(ll["endLaneIndex"])
    return moves, receivers, sampled


def case_analysis(row):
    """Bound storage, replay static on identical inputs, score exact cohort labels."""
    case = NEW / "cases" / f"original_seed{row['seed']}_{row['name']}"
    cache = case / "receiving_analysis.json"
    if cache.exists():
        return json.loads(cache.read_bytes())
    kind = row["controller"]
    audits = {(int(r["time_s"]), r["intersection"]): json.loads(r["audit_json"])
              for r in rows(case / "receiving_audit.csv.gz") if int(r["time_s"]) >= 600}
    binding = dict(seed=row["seed"], kind=kind, condition=row["condition"], decisions=len(audits),
                   some_phase_storage_binding=sum(any(float(a["nominal_scores"][p]) - d["score"] > 1e-7
                       for p, d in a["phases"].items()) for a in audits.values()),
                   storage_changes_action=sum(a["receiving_changes_action"] for a in audits.values()),
                   same_state_static_changes=0)
    result = dict(binding=binding)
    with gzip.open(case / "network.csv.gz", "rb") as file:
        result["network_sha256"] = hashlib.sha256(file.read()).hexdigest()
    if kind == "receive_future":
        moves, receivers, sampled = netinfo()
        active = {r: {} for r in sampled}
        intervals = defaultdict(list)
        for r in rows(case / "boundary_events.csv.gz"):
            road = r["road"]
            if road not in sampled:
                continue
            t = int(r["time_s"])
            for vehicle in json.loads(r["departed_ids"]):
                intervals[road].append((active[road].pop(vehicle), t))
            for vehicle in json.loads(r["entered_ids"]):
                active[road][vehicle] = t
        for road, present in active.items():
            intervals[road].extend((start, 3600) for start in present.values())
        intervals = {r: np.asarray(v, dtype=int).reshape(-1, 2) for r, v in intervals.items()}
        errors, zeros = [], []
        diagnostic_case = str(row["seed"]) == "11" and row["condition"] == "D10"
        physical = {}
        if diagnostic_case:
            for r in rows(case / "detector_audit.csv.gz"):
                t = int(r["time_s"])
                if t >= 600 and t % 35 == 0:
                    physical[t, r["road"]] = json.loads(r["continuous_spillback_flags"])
        diagnostics = []
        for decision in rows(case / "decisions.csv.gz"):
            t = int(decision["time_s"])
            if t < 600:
                continue
            raw = json.loads(decision["input_json"])
            audit = audits[t, raw["intersection"]]
            outgoing = []
            for item in raw["outgoing"]:
                item = dict(item)
                for field in ("message", "previous_message"):
                    if item[field]:
                        item[field] = Message(**item[field])
                outgoing.append(Outgoing(**item))
            view = View(t, raw["intersection"], raw["phase"], raw["phase_elapsed"],
                        tuple(tuple(q) for q in raw["queues"]), tuple(outgoing),
                        tuple(tuple(b) for b in raw["background"]))
            counts = audit["estimated_counts"]
            static_scores = {p: rollout(view, links, counts, {r: [0.] * 35 for r in counts}, p)["score"]
                             for p, links in moves[view.intersection].items()}
            binding["same_state_static_changes"] += select(view, moves[view.intersection], static_scores) != int(decision["action"])
            if t in range(630, 3501, 175):
                for item in outgoing:
                    if item.road not in sampled or not item.message:
                        continue
                    periods = intervals.get(item.road, np.empty((0, 2), dtype=int))
                    actual = int(np.sum((periods[:, 0] <= t) & (periods[:, 1] > t) & (periods[:, 1] <= t + 35)))
                    errors.append(abs(audit["forecast_departures"][item.road] - actual))
                    zeros.append(actual)
            if diagnostic_case:
                demanded = {lane for lane, q, wait in view.queues if q > 0}
                internal = {item.road for item in outgoing if not item.external_sink}
                connections = [(lane, road) for lane, road in set(sum(moves[view.intersection].values(), ()))
                               if lane in demanded and road in internal and physical.get((t, road))]
                blocked = [(lane, road) for lane, road in connections if
                           all(physical[t, road][idx] for idx in receivers[view.intersection, lane, road])]
                affected = [(lane, road) for lane, road in connections if
                            any(physical[t, road][idx] for idx in receivers[view.intersection, lane, road])]
                modeled = any(float(audit["nominal_scores"][p]) - d["score"] > 1e-7 for p, d in audit["phases"].items())
                diagnostics.append(dict(time_s=t, intersection=view.intersection,
                    demanded_spatially_blocked_movements=len(blocked),
                    demanded_spatially_affected_movements=len(affected), any_storage_binding=int(modeled),
                    entrance_warning_roads=sum(item.entrance_stopped for item in outgoing)))
        result["forecast"] = dict(seed=row["seed"], condition=row["condition"], observations=len(errors),
                                   forecast_mae=mean(errors), zero_departure_mae=mean(zeros))
        if diagnostic_case:
            write(RUN / "spatial_diagnostic.csv", diagnostics)
    temp = cache.with_suffix(".tmp")
    temp.write_text(json.dumps(result), encoding="utf-8")
    temp.replace(cache)
    return result


def clock_hash(case):
    evidence = hashlib.sha256((case / "messages.csv.gz").read_bytes()).hexdigest()
    saved = case / "message_clock_hash.json"
    if saved.exists():
        cached = json.loads(saved.read_bytes())
        if cached["messages_sha256"] == evidence:
            return cached["clock_sha256"]
    h = hashlib.sha256()
    for r in rows(case / "messages.csv.gz"):
        h.update(("|".join(r[k] for k in ("road", "sequence", "sampled_at", "sent_at", "arrived_at")) + "\n").encode())
    digest = h.hexdigest()
    saved.write_text(json.dumps(dict(messages_sha256=evidence, clock_sha256=digest)), encoding="utf-8")
    return digest


def main():
    verification = json.loads((NEW / "verification.json").read_bytes())
    assert verification["status"] == "VERIFIED" and verification["verified_cases"] == 45
    environment = json.loads((RUN / "environment.json").read_bytes())
    prior_environment = json.loads((ROOT / "results/experiment_003/cross_city_v1/provenance.json").read_bytes())
    assert environment["simulation"]["cityflow_module_sha256"] == prior_environment["cityflow_sha256"]
    frozen = json.loads((RUN / "code_sha256.json").read_bytes())
    for relative in ("src/delayed_tsc/core.py", "src/delayed_tsc/receiving.py", "src/delayed_tsc/crest.py"):
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == frozen[relative]
    analysis_code = RUN / "analysis_code"
    analysis_code.mkdir(exist_ok=True)
    analysis_hashes = {}
    for name in ("report_ny_receiving.py", "preanalyze_ny_receiving.py", "diagnose_ny_storage.py",
                 "diagnose_ny_entrance.py", "assist_ny_verification.py", "cache_ny_learning.py",
                 "cache_ny_message_clocks.py", "capture_ny_environment.py"):
        source = ROOT / "scripts" / name
        shutil.copy2(source, analysis_code / name)
        analysis_hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    (RUN / "analysis_code_sha256.json").write_text(json.dumps(analysis_hashes, indent=2), encoding="utf-8")
    provenance = json.loads((NEW / "model_provenance.json").read_bytes())
    for variable, kind in (("CREST_GRU_MODEL", "current"), ("CREST_FUTURE_MODEL", "future")):
        for name, digest in provenance[variable].items():
            assert hashlib.sha256((RUN / "learning" / kind / "model" / name).read_bytes()).hexdigest() == digest
    summaries = list(rows(NEW / "summary.csv"))
    for row in summaries:
        row["condition"] = re.search(r"(R0_10|D0|D5|D10|D30)$", row["name"])[0]
    assert len(summaries) == 45
    write(RUN / "combined_summary.csv", summaries)
    grouped, lookup = defaultdict(list), {}
    for row in summaries:
        grouped[row["controller"], row["condition"]].append(row)
        lookup[row["seed"], row["controller"], row["condition"]] = row
    effects = []
    for row in summaries:
        if row["controller"] == "receive_future":
            for ref in KINDS[:2]:
                baseline = lookup[row["seed"], ref, row["condition"]]
                effects.append(dict(seed=row["seed"], condition=row["condition"], reference=ref,
                                    **{k: float(row[k]) - float(baseline[k]) for k in METRICS}))
    write(RUN / "paired_control_differences.csv", effects)
    delay_effects = []
    for row in summaries:
        if row["condition"] == "D0":
            continue
        baseline = lookup[row["seed"], row["controller"], "D0"]
        delay_effects.append(dict(seed=row["seed"], kind=row["controller"], condition=row["condition"],
                                  **{k: float(row[k]) - float(baseline[k]) for k in METRICS}))
    write(RUN / "own_D0_delay_effects.csv", delay_effects)
    analyses = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(case_analysis, row): row for row in summaries}
        for future in as_completed(jobs):
            result = future.result()
            analyses.append(result)
            print("ANALYZED", len(analyses), "/45", jobs[future]["name"], jobs[future]["seed"], flush=True)
    binding = [a["binding"] for a in analyses]
    forecasts = [a["forecast"] for a in analyses if "forecast" in a]
    write(RUN / "receiving_binding.csv", binding)
    write(RUN / "cohort_forecast_errors.csv", forecasts)
    fingerprints = [dict(seed=a["binding"]["seed"], condition=a["binding"]["condition"], kind=a["binding"]["kind"],
                         network_sha256=a["network_sha256"]) for a in analyses]
    write(RUN / "trajectory_fingerprints.csv", fingerprints)
    # Per-packet random delays must share the exact message schedule across all three policies.
    clocks = []
    for seed in ("11", "42", "1024"):
        digests = []
        for kind in KINDS:
            case = NEW / "cases" / f"original_seed{seed}_{kind.removeprefix('receive_')}_R0_10"
            digests.append(clock_hash(case))
            print("CLOCK", seed, kind, flush=True)
        assert len(set(digests)) == 1
        clocks.append(dict(seed=seed, sha256=digests[0]))
    model = json.loads((RUN / "learning/future/model/model.json").read_bytes())
    text = ["# 纽约高需求：未来接收能力是否带来额外收益", "",
        "## 1. 要检验什么", "",
        "济南上一轮三方案轨迹完全相同，且总储车约束未激活，因此无法检验预测腾出空间的控制价值。本轮复用原纽约高需求道路和15841条合法需求，不另行增流：196个路口、每次一小时、前600秒热身、35秒选灯。三种方案的局部队列、服务时钟、相位选择和当前占用估计相同。", "",
        "- unlimited：忽略道路总储车上限，仍保留本地出口受阻警示及放行率限制。",
        "- static：在上述规则上，只使用目前剩余空位。",
        "- future：另外预测当前在路车辆在未来35秒离开后腾出的空间，逐秒试算候选相位。", "",
        "**模型训练与比较边界。** 济南权重直接迁移纽约的离线误差不佳，保留于ny_receiving_v1；在任何新控制器闭环运行之前，v2改用单独重采样的纽约训练/验证需求拟合相同结构。六份训练与两份验证需求按轨迹划分，模型按验证误差锁定；正式比较仍使用原15841条需求。它属于同路网经标定实验，不能称为跨城零样本迁移。该原需求已被用于前期诊断，也不是最终盲测集。", "",
        f"未来模型训练样本{model['training_samples']:,}，验证样本{model['validation_samples']:,}，验证尺度选择{model['compensation_scale']}；5/10/20/35秒混合预测时距的各候选验证误差{model['validation_mae_by_scale']}。控制器只接触本地检测区、本地计数及已收到的历史消息；当前全路段真值和未来边界事件仅作离线标签/评价。", "",
        "## 2. 闭环结果", "",
        "每个表格数值是固定需求、三个仿真种子的均值；三个种子不是三个独立交通日。停驶P95统计600–3600秒内各车辆累计停驶时间，包含尚未完成行程的车辆，因此避免只看已驶离车辆造成的偏差。连续回溢使用独立空间排队判据。", "",
        "|延迟|方案|完成车辆|停驶P95（秒）|平均停驶车辆|连续回溢（车道·秒）|期末入口缓冲车辆|",
        "|---|---|---:|---:|---:|---:|---:|"]
    for condition in CONDITIONS:
        for kind in KINDS:
            subset = grouped[kind, condition]
            values = [mean(float(r[k]) for r in subset) for k in (METRICS[0], METRICS[1], METRICS[2], METRICS[3], "entry_buffer_at_end")]
            text.append(f"|{condition}|{kind[8:]}|" + "|".join(f"{v:.2f}" for v in values) + "|")
    text += ["", "## 3. 预测的独立增量", "",
        "下表为future减去同种子、同延迟基线：完成量正数较好，其余三列负数较好。种子逐项配对后取均值，不把决策次数当独立样本做显著性检验。", "",
        "|延迟|对照|完成量差|停驶P95差（秒）|平均停驶车辆差|连续回溢差（车道·秒）|", "|---|---|---:|---:|---:|---:|"]
    for condition in CONDITIONS:
        for reference in KINDS[:2]:
            subset = [r for r in effects if r["condition"] == condition and r["reference"] == reference]
            text.append(f"|{condition}|{reference[8:]}|" + "|".join(f"{mean(r[k] for r in subset):+.2f}" for k in METRICS[:4]) + "|")
    if all(row[k] == 0 for row in delay_effects for k in METRICS[:7]):
        text += ["", "三种方案分别与自身同种子D0配对后，所有非零延迟条件的交通指标变化也均为零，见own_D0_delay_effects.csv。当前估计误差随消息滞后改变，但未传递为选灯或交通轨迹差异；这不能推翻之前其他评分策略中已经观察到的延迟影响。"]
    text += ["", "## 4. 约束是否影响决策", "",
        "“任一相位受限”指储车上限使该相位得分低于无限储车的同状态得分。“改选”指最终动作改变；120秒服务优先规则仍可能覆盖纯分数选择。“同状态static改选”是在future实际遇到的同一输入上撤去未来驶出，仅重新算选择；它用于机制归因，不是另一个闭环的反事实结果。", "",
        "|延迟|方案|决策数|任一相位受储车限制|储车限制导致改选|future相对同状态static改选|", "|---|---|---:|---:|---:|---:|"]
    for condition in CONDITIONS:
        for kind in KINDS:
            subset = [r for r in binding if r["condition"] == condition and r["kind"] == kind]
            vals = [sum(r[k] for r in subset) for k in ("decisions", "some_phase_storage_binding", "storage_changes_action", "same_state_static_changes")]
            shown = [str(v) for v in vals[:3]] + [str(vals[3]) if kind == "receive_future" else "—"]
            text.append(f"|{condition}|{kind[8:]}|" + "|".join(shown) + "|")
    text += ["", "## 5. 未来驶出误差", "",
        "在预先固定哈希抽取的64条内路、630秒起每175秒的样本点，比较future自身轨迹上决策时已在路车辆未来35秒离开的数量。零驶出是static隐含的保守假设；只在全选样点报告，不按误差筛选。这是固定道路样本的总体误差，不是接收受限流向的专项精度，不能单独证明模型能准确判断关键堵塞。", "",
        "|延迟|当前车辆数MAE（辆）|未来驶出MAE（辆）|零驶出MAE（辆）|未来样本数|", "|---|---:|---:|---:|---:|"]
    for condition in CONDITIONS:
        subset = [r for r in forecasts if r["condition"] == condition]
        current_error = mean(float(r["mean_absolute_road_count_error"]) for r in grouped["receive_future", condition])
        text.append(f"|{condition}|{current_error:.4f}|{mean(r['forecast_mae'] for r in subset):.4f}|{mean(r['zero_departure_mae'] for r in subset):.4f}|{sum(r['observations'] for r in subset)}|")
    diagnostic = list(rows(RUN / "spatial_diagnostic.csv"))
    cross = {(p, m): sum((int(r["demanded_spatially_blocked_movements"]) > 0) == p and bool(int(r["any_storage_binding"])) == m for r in diagnostic)
             for p in (False, True) for m in (False, True)}
    text += ["", "## 6. 空间回溢与道路总空位是否一致", "",
        "固定检查future、D10、种子11：若一个有需求流向所连的下游接收车道均满足连续排队回到入口判据，记为空间受阻。它与道路总储车约束是不同概念：某一车道堵死时，其他车道仍可能有空位。本地20米入口警示在三方案中均保留；因此unlimited也可能主动抑制受阻出口。", "",
        "|空间受阻|总储车约束受限|决策数|", "|---|---|---:|"]
    for (physical, modeled), n in cross.items():
        text.append(f"|{'是' if physical else '否'}|{'是' if modeled else '否'}|{n}|")
    text += ["", f"另有{sum(int(r['demanded_spatially_affected_movements']) > 0 for r in diagnostic)}次决策至少一个有需求流向所连的部分接收车道回溢；这不等于其所有可达接收车道都不可用。诊断仅用来区分局部拥堵、可达车道阻塞与总储车耗尽，不把三者混称同一种接收受限。"]
    spatial = json.loads((RUN / "storage_spatial_diagnostic.json").read_bytes())
    text += ["", f"**补充探索性核对。** 同一个固定诊断组共有{spatial['road_time_samples']:,}个道路×决策时刻样本，其中{spatial['any_lane_spillback_samples']:,}个至少一条车道连续回溢；这些样本中，整路名义剩余空间全部不小于15辆，最少仍有{spatial['min_aggregate_free_with_spillback']}辆空位，整路最大占用率仅{spatial['max_aggregate_occupancy_ratio_with_spillback']:.2%}。名义空位不等于当前车辆实际可用的接收空间。静态roadLink允许到达的车道也不等于特定车辆为下次转向实际需要进入的车道，因此“全部可达车道受阻”的判据可能偏保守。这项诊断在看到首批总储车约束未激活后增加，用于解释机制，不作为预注册的性能检验。"]
    entrance = json.loads((RUN / "entrance_rate_diagnostic.json").read_bytes())
    text += ["", f"**实际影响评分的是哪项限制？** 固定组{entrance['decisions']:,}次决策中，{entrance['any_entrance_warning']:,}次看到至少一个出口入口受阻警示。仅在同一输入上取消该限流、不设总储车上限，可使{entrance['common_entrance_rate_limit_changes_any_score']:,}次决策的至少一个候选得分提高，并使{entrance['common_entrance_rate_limit_changes_selected_action']:,}次最终选择改变。可见三方案共同的入口限流确实影响了控制，而新增的总储车约束没有影响。当前future只释放未来储车空间，不随预测改变入口限流，因而未针对主要生效瓶颈提供新信息。这是离线同状态机制分析，不代表取消警示的另一闭环能改善交通。"]
    identical = sum(len({r["network_sha256"] for r in fingerprints if r["seed"] == seed and r["condition"] == c}) == 1
                    for seed in ("11", "42", "1024") for c in CONDITIONS)
    constrained = sum(r["some_phase_storage_binding"] for r in binding if r["kind"] != "receive_unlimited")
    future_changes = sum(r["same_state_static_changes"] for r in binding if r["kind"] == "receive_future")
    if identical == 15 and constrained == 0:
        conclusion = ("**本轮结果：未观察到未来预测的额外控制收益。** 三方案在全部15个种子×延迟组合中逐秒交通轨迹完全相同，"
                      "尽管场景中存在连续回溢，道路总储车约束未在候选评分中激活。因此本轮检验暴露的是总量接收建模与局部拥堵之间的缺口，"
                      "还不能据此否定更贴近接收车道和入口空间的未来预测。")
    else:
        conclusion = (f"**本轮机制概况：** 三方案有{identical}/15组逐秒交通轨迹完全相同；static/future共有{constrained}次决策的候选相位受总储车约束，"
                      f"future相对同状态static有{future_changes}次改选。是否获得稳定额外收益须结合逐种子配对表，不能只看预测误差或改选次数。")
    text[2:2] = [conclusion, ""]
    text += ["", "## 7. 核验与解释限制", "",
        f"45组运行完成独立逐项核验；三种方案在{identical}/15个种子×延迟组合中全网逐秒轨迹完全一致。逐包随机延迟的9组消息时间表逐条哈希一致，固定延迟另由独立核验器检查。CityFlow二进制哈希与原实验003纽约运行完全一致；Python、NumPy及训练用PyTorch版本记录于environment.json。模型、原需求、控制代码和分析代码哈希保存于运行目录。", "",
        f"全部45组共有{len(set(r['network_sha256'] for r in fingerprints))}种不同的全网逐秒物理轨迹。若不同种子仍得到相同轨迹，说明它们在本固定需求与控制设置中没有带来额外的交通变化；不能将45组当作45个独立交通样本或据此声称跨交通日鲁棒。", "",
        "本轮没有强化学习训练：使用监督GRU估计加显式候选相位试算。未来驶出预测沿用行为策略学得的条件规律，没有显式模拟邻居对本路口候选相位的反应；道路容量仍用整条道路所有车道合计，空间队尾、转向专用车道和入口局部阻塞可能无法由一个总数表达。收益与失败都应限定于这一实现，不能据此声称所有未来预测有用或无用。", "",
        "[实验协议](../../../docs/experiment_008_protocol.md) · [45组汇总](combined_summary.csv) · [逐种子配对](paired_control_differences.csv) · [约束与动作](receiving_binding.csv) · [预测误差](cohort_forecast_errors.csv) · [空间诊断](spatial_diagnostic.csv) · [独立核验](evaluation/verification.json)"]
    (RUN / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    (RUN / "analysis_verification.json").write_text(json.dumps(dict(status="VERIFIED", cases=45,
        random_delay_clock_hashes=clocks, model_provenance=provenance,
        environment_sha256=hashlib.sha256((RUN / "environment.json").read_bytes()).hexdigest(),
        spatial_diagnostic_sha256=hashlib.sha256((RUN / "storage_spatial_diagnostic.json").read_bytes()).hexdigest(),
        entrance_diagnostic_sha256=hashlib.sha256((RUN / "entrance_rate_diagnostic.json").read_bytes()).hexdigest(),
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2), encoding="utf-8")
    brief = ["# 纽约高需求：接收能力三方案对照简报", "", conclusion, "",
             "## 做了什么", "",
             "复用之前纽约196个路口和15841条合法需求，每组运行3600秒，600秒后统计。比较忽略总储车上限、只算当前空位、加上未来35秒腾出空间三种方案。0/5/10/30秒固定延迟和逐包随机0–10秒，各三个种子，共45组；六组140秒验收另计。", "",
             "济南模型直接迁移纽约时预测变差，因此先单独生成六份纽约训练需求、两份验证需求，训练并锁定相同结构的两预测器，再测试原需求。没有更改正式需求，也没有根据本轮交通结果调参；本轮是同城标定，不是跨城零样本迁移。", "",
             "## 结果怎么看", "",
             "以下为10秒延迟、三个种子的均值。完成量越高越好，其余两项越低越好。", "",
             "|方案|完成车辆|停驶P95（秒）|连续回溢（车道·秒）|", "|---|---:|---:|---:|"]
    for kind in KINDS:
        group = grouped[kind, "D10"]
        brief.append(f"|{kind[8:]}|" + "|".join(f"{mean(float(r[k]) for r in group):.2f}" for k in (METRICS[0], METRICS[1], METRICS[3])) + "|")
    brief += ["", f"在static/future共{sum(r['decisions'] for r in binding if r['kind'] != 'receive_unlimited'):,}次热身后决策中，总储车限制使任一候选相位得分下降的次数为{constrained}；future相对同状态static的改选为{future_changes}次。", "",
              f"future自身轨迹的固定抽样共{sum(r['observations'] for r in forecasts):,}个点，35秒驶出预测MAE约{mean(r['forecast_mae'] for r in forecasts):.3f}辆，零驶出假设约{mean(r['zero_departure_mae'] for r in forecasts):.3f}辆。预测误差下降并不自动产生交通收益。", "",
              f"补充诊断发现：固定D10、种子11组的{spatial['any_lane_spillback_samples']:,}个车道回溢道路×时刻样本，整条道路按总容量计算最少仍有{spatial['min_aggregate_free_with_spillback']}辆名义空位。这解释了为什么有局部堵车，总储车公式却没有限制放行。此项为解释阴性结果增加的探索性分析。", "",
              f"同状态回算还发现：三方案共同的入口受阻限流在{entrance['common_entrance_rate_limit_changes_any_score']:,}次决策中降低了候选得分，改变了{entrance['common_entrance_rate_limit_changes_selected_action']:,}次选灯。当前未来预测只增加储车额度，没有预测入口何时恢复，所以没有改变这项主要生效限制。此分析不等于取消警示后的闭环性能比较。", "",
              "## 对后续方案的含义", "",
              "这轮能检验当前实现是否有增量，不能保证仅换到拥堵路网就会激活其总储车约束。需要把道路总空位、实际可达接收车道、入口阻塞和队尾位置分开建模，并检查预测是否真的改变服务选择。仍应保留这轮阴性结果，不能通过事后改需求或缩容量制造收益。", "",
              "完整结果和每种延迟、每个种子的配对差见[详细报告](../results/experiment_008/ny_receiving_v2/report.md)，[独立核验](../results/experiment_008/ny_receiving_v2/evaluation/verification.json)，[实验协议](../docs/experiment_008_protocol.md)。"]
    (ROOT / "reports/纽约高需求-接收能力三方案对照简报.md").write_text("\n".join(brief) + "\n", encoding="utf-8")
    (RUN / "progress.json").write_text(json.dumps(dict(status="VERIFIED", stage="ANALYSIS_COMPLETED",
        completed=45, planned=45, smoke_verified=6)), encoding="utf-8")
    print("REPORT", RUN / "report.md", flush=True)


if __name__ == "__main__":
    main()
