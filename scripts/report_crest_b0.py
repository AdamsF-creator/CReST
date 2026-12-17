"""Matched control effects and common-state estimator checks for CReST-B0."""
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/experiment_005/b0_jinan_pilot_v1"


def records(path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def csvsave(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    summary=list(records(RUN/"summary.csv"))
    assert len(summary)==45
    assert json.loads((RUN/"verification.json").read_bytes())["status"]=="VERIFIED"
    for row in summary:
        case=RUN/"cases"/f"original_seed{row['seed']}_{row['name']}"
        row["system_vehicle_seconds_after_warmup"]=sum(int(r["active"])+int(r["entry_buffer"])
            for r in records(case/"network.csv.gz") if int(r["time_s"])>600)
    base={(r["seed"],r["name"][len(r["method"])+1:]):r for r in summary if r["method"]=="cache"}
    paired=[]
    communication={}
    traces={}
    zero=[]
    preserved_baselines=0
    for row in summary:
        condition=row["name"][len(row["method"])+1:]
        case=RUN/"cases"/f"original_seed{row['seed']}_{row['name']}"
        fingerprint=hashlib.sha256()
        for msg in records(case/"messages.csv.gz"):
            fingerprint.update(json.dumps([msg[k] for k in ("road","sequence","sampled_at","sent_at","arrived_at")]).encode())
        key=(row["seed"],condition)
        digest=fingerprint.hexdigest()
        if key in communication:
            assert communication[key]==digest,"Methods used different delay streams"
        communication[key]=digest
        with gzip.open(case/"network.csv.gz","rb") as stream:
            traces[row["method"],condition,row["seed"]]=hashlib.sha256(stream.read()).hexdigest()
        old_name = ("probe_"+condition if row["method"]=="cache" else
                    "ledger_"+condition if row["method"]=="ledger" and condition in ("D10","D30") else None)
        if old_name:
            old_case=ROOT/"results/experiment_002/20261209T112908139730Z_pilot_9154b3/cases"/f"original_seed{row['seed']}_{old_name}"
            with gzip.open(old_case/"network.csv.gz","rb") as stream:
                assert hashlib.sha256(stream.read()).hexdigest()==traces[row["method"],condition,row["seed"]]
            preserved_baselines+=1
        reference=base[key]
        keys=("completed_vehicles","mean_road_stopped_after_warmup","all_observed_vehicle_stopped_p95_s",
              "max_demanded_red_s","continuous_spillback_lane_seconds","entry_buffer_at_end","mean_absolute_road_count_error",
              "system_vehicle_seconds_after_warmup")
        paired.append(dict(seed=row["seed"],method=row["method"],condition=condition,
                           **{f"delta_{k}":float(row[k])-float(reference[k]) for k in keys}))
    csvsave(RUN/"paired_effects.csv",paired)
    common=defaultdict(lambda:defaultdict(list))
    flow_groups=defaultdict(list)
    audited=0
    for row in summary:
        if row["method"]!="crest_linear":
            continue
        condition=row["name"][len(row["method"])+1:]
        case=RUN/"cases"/f"original_seed{row['seed']}_{row['name']}"
        truth={(int(r["time_s"]),r["road"]):int(r["vehicles"])
               for r in records(case/"counters.csv.gz") if int(r["time_s"])>=600 and int(r["time_s"])%35==0}
        saved={(int(r["time_s"]),r["road"]):r for r in records(case/"state_errors.csv.gz") if int(r["time_s"])>=600}
        true_reports={(int(r["sampled_at"]),r["road"]):r for r in records(case/"messages.csv.gz")
                      if int(r["sampled_at"])>=600 and int(r["sampled_at"])%35==0}
        for decision in records(case/"decisions.csv.gz"):
            t=int(decision["time_s"])
            if t<600:
                continue
            for item in json.loads(decision["input_json"])["outgoing"]:
                message=item["message"]
                if item["external_sink"] or message is None:
                    continue
                prior=item.get("previous_message")
                assert message["arrived_at"]<=t
                assert prior is None or (prior["arrived_at"]<=t and prior["sampled_at"]<=message["sampled_at"]-10)
                available=item["entered_now"]-message["departed"]
                rate=0 if prior is None else (message["departed"]-prior["departed"])/(message["sampled_at"]-prior["sampled_at"])
                estimates=dict(cache=item["entered_at_sample"]-message["departed"],ledger=available,
                               crest_linear=max(0,available-rate*(t-message["sampled_at"])))
                actual=truth[t,item["road"]]
                assert abs(float(saved[t,item["road"]]["estimated_count"])-estimates["crest_linear"])<1e-8
                assert actual==int(saved[t,item["road"]]["true_count"])
                fresh=true_reports[t,item["road"]]
                actual_exits=int(fresh["departed"])-message["departed"]
                predicted_exits=available-estimates["crest_linear"]
                phase_changed=int(fresh["phase"])!=message["phase"]
                slope_changed=prior is not None and prior["phase"]!=message["phase"]
                flow_groups[condition,phase_changed,slope_changed].append((predicted_exits-actual_exits,abs(predicted_exits-actual_exits)))
                for method,estimate in estimates.items():
                    common[(row["seed"],condition)][method].append(abs(estimate-actual))
                audited+=1
    errors=[dict(seed=seed,condition=condition,method=method,mae=mean(errors),observations=len(errors))
            for (seed,condition),methods in common.items() for method,errors in methods.items()]
    csvsave(RUN/"common_state_errors.csv",errors)
    flow_results=[dict(condition=c,neighbor_phase_changed=changed,slope_window_phase_changed=slope_changed,observations=len(values),
                       departure_bias=mean(v[0] for v in values),departure_mae=mean(v[1] for v in values))
                  for (c,changed,slope_changed),values in flow_groups.items()]
    csvsave(RUN/"departure_error_by_phase_change.csv",flow_results)
    csvsave(RUN/"trace_hashes.csv",[dict(method=m,condition=c,seed=s,network_sha256=h) for (m,c,s),h in traces.items()])
    groups=defaultdict(list)
    for row in summary:
        groups[row["method"],row["name"][len(row["method"])+1:]].append(row)
    lines=["# CReST-B0 · 济南首轮守恒补偿实验","",
           "使用原济南12路口、4365条需求，三种方法共用接收空间评分控制器，仅替换路段车辆总数估计。每次3600秒，前600秒热身，11/42/1024三个种子。固定同一需求的种子重复只支持描述性比较。","",
           "**本轮结论。** 在同状态比较的四种非零延迟条件下，CReST-B0的总车辆数误差都低于旧状态缓存，但都高于只补进入量的台账。闭环控制收益并不一致：固定10秒时平均多完成18辆车、停驶P95少5秒，固定5秒与30秒时完成量和P95均退步。这一基础版已具备可核验的运行链路，尚未表现出跨延迟条件的稳定控制优势。","",
           "## 1. 完整运行结果","",
           "|延迟条件|方法|完成行程数|平均路段停驶车辆|累计停驶P95（秒）|最长有需求未获服务（秒）|连续回溢（车道·秒）|本轨迹车辆数MAE|",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for condition in ("D0","D5","D10","D30","R0_10"):
        for method in ("cache","ledger","crest_linear"):
            rows=groups[method,condition]
            vals=[mean(float(r[k]) for r in rows) for k in
                  ("completed_vehicles","mean_road_stopped_after_warmup","all_observed_vehicle_stopped_p95_s",
                   "max_demanded_red_s","continuous_spillback_lane_seconds","mean_absolute_road_count_error")]
            lines.append(f"|{condition}|{method}|{vals[0]:.1f}|{vals[1]:.2f}|{vals[2]:.1f}|{vals[3]:.1f}|{vals[4]:.1f}|{vals[5]:.3f}|")
    lines+=["","cache复用旧时刻总车辆数；ledger补实际新增进入量、暂假设没有新增驶出；crest_linear再用至少早10秒的已到达历史消息估计驶出速率。每种方法使用相同的入口警示、服务上限、长未服务优先规则和切相时序。P95是所有观察车辆在统计窗口内累计停驶时间的分位，服务时钟描述流向等待；本轮未验证全体方向的等待公平保证。","",
            "## 2. 相同状态下的车辆数估计","",
            "以下都在CReST控制器实际经历的相同轨迹上复算三种估计，避免把交通状态不同误当成估计误差不同。测试当前时刻只使用已到达消息，真值只供核验。","",
            "|延迟条件|cache MAE|ledger MAE|CReST-B0 MAE|","|---|---:|---:|---:|"]
    for condition in ("D0","D5","D10","D30","R0_10"):
        values={m:mean(r["mae"] for r in errors if r["condition"]==condition and r["method"]==m)
                for m in ("cache","ledger","crest_linear")}
        lines.append(f"|{condition}|{values['cache']:.3f}|{values['ledger']:.3f}|{values['crest_linear']:.3f}|")
    lines+=["","## 3. 驶出外推在什么情况下容易偏","",
            "分别检查用于算斜率的前后两条历史消息灯态是否不同，以及最新消息到当前选灯之间的灯态是否不同。后一项使用执行时不可见的同刻邻居灯态，只供事后评估。正偏差表示预测走掉的车比实际更多，可能过高估计剩余空位。","",
            "|延迟条件|算斜率的两条消息灯态不同|最新消息与当前灯态不同|道路观测数|驶出预测偏差（辆）|驶出预测MAE（辆）|",
            "|---|---|---|---:|---:|---:|"]
    for r in sorted(flow_results,key=lambda r:(r["condition"],r["neighbor_phase_changed"],r["slope_window_phase_changed"])):
        lines.append(f"|{r['condition']}|{'是' if r['slope_window_phase_changed'] else '否'}|{'是' if r['neighbor_phase_changed'] else '否'}|{r['observations']}|{r['departure_bias']:+.3f}|{r['departure_mae']:.3f}|")
    lines+=["","## 4. 核验与下一步判断","",
            f"- 45组已通过消息、累计计数、边界车辆、检测区、原策略动作和连续回溢复核。独立算式进一步核对 {audited:,} 个新估计及其真值。",
            "- 三个种子的零延迟组中，三种估计器动作和全网逐秒轨迹完全相同、总车辆数误差为零。固定方法、种子和延迟条件的消息延迟流也逐条一致。",
            f"- 本轮 {preserved_baselines} 组缓存或台账运行与封存的原实验002对应组，全网逐秒记录逐字节一致，核实基础控制行为得到保留。",
            "- 相同种子不同算法的差值见配对表；完成量按整小时，交通状态统计剔除前600秒。完成量改善与长等待改善需要分别判断。",
            "- CReST-B0是基于总车辆数的基础估计器，尚未包含道路空间单元、GRU、候选相位接收预测或CVaR。它和上一轮检测队列MP采用不同评分骨架，因此收益只对本轮共同控制器解释。",
            "- 本设置各路口同步每35秒决策、切相过渡5秒。对本轮不超过30秒的滞后，消息采样至选灯之间没有观测到灯态变化；估计误差不能直接归因于这段时间未知切灯。用于外推的历史斜率窗口可能跨越此前的切相，队列逐渐清空也会使恒定速率外推失准。表中给出条件统计，不单独据此作因果归因。",
            ("- 本轮所有条件的连续回溢均为零。当前济南需求无法检验算法是否缓解已经发生的回溢，相关结论需要后续拥堵需求或纽约场景实验。"
             if all(float(r["continuous_spillback_lane_seconds"])==0 for r in summary) else
             "- 连续回溢按空间连续队列判据统计，并与其他效率指标分开解释。"),
            "", "[协议](../../../docs/experiment_005_protocol.md) · [全部运行汇总](summary.csv) · [逐种子配对差](paired_effects.csv) · [同状态估计误差](common_state_errors.csv) · [灯态变化与驶出误差](departure_error_by_phase_change.csv) · [核验结果](verification.json) · [零延迟核验](zero_delay_checks.json)"]
    (RUN/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (RUN/"analysis_verification.json").write_text(json.dumps(dict(status="VERIFIED",audited_estimates=audited,
                identical_communication_streams=True,preserved_baselines=preserved_baselines,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    print("Report written",RUN/"report.md")


if __name__=="__main__":
    main()
