"""Compare receiving-aware phase ranking and its ablations on the fixed benchmark."""
import csv
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import mean
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from delayed_tsc.core import Message,Outgoing,View
from delayed_tsc.receiving import rollout,select

RUN=ROOT/"results/experiment_007/b2_jinan_v1"
NEW=RUN/"evaluation"
OLD=ROOT/"results/experiment_005/b0_jinan_pilot_v1"
PREV=ROOT/"results/experiment_006/b1_jinan_v1/evaluation"
CONDITIONS=("D0","D5","D10","D30","R0_10")
LABELS=("cache","ledger","crest_linear","crest_gru","receive_unlimited","receive_static","receive_future")


def rows(path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf-8",newline="") as file:
        yield from csv.DictReader(file)


def write(path,data):
    with path.open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def label(row):
    return row["controller"] if row["controller"].startswith("receive_") else row["method"]


def clock_hash(case):
    h=hashlib.sha256()
    for r in rows(case/"messages.csv.gz"):
        h.update(json.dumps([r[k] for k in ("road","sequence","sampled_at","sent_at","arrived_at")]).encode())
    return h.hexdigest()


def main():
    assert json.loads((NEW/"verification.json").read_bytes())["status"]=="VERIFIED"
    provenance=json.loads((NEW/"model_provenance.json").read_bytes())
    for variable,folder in (("CREST_GRU_MODEL",ROOT/"results/experiment_006/b1_jinan_v1/model"),("CREST_FUTURE_MODEL",RUN/"model")):
        for name,h in provenance[variable].items():
            assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==h
    summaries=[]
    for source in (OLD,PREV,NEW):
        for row in rows(source/"summary.csv"):
            row["label"]=label(row)
            row["condition"]=re.search(r"(R0_10|D0|D5|D10|D30)$",row["name"])[0]
            row["source"]=str(source.relative_to(ROOT))
            summaries.append(row)
    assert len(summaries)==105
    write(RUN/"combined_summary.csv",summaries)
    grouped=defaultdict(list)
    lookup={}
    for row in summaries:
        grouped[row["label"],row["condition"]].append(row)
        lookup[row["seed"],row["label"],row["condition"]]=row
    data_manifest=json.loads((NEW/"data_manifest.json").read_bytes())
    net=json.loads((ROOT/"data/derived"/data_manifest["data_key"]/"roadnet.json").read_bytes())
    moves={}
    for node in net["intersections"]:
        if node["virtual"]:
            continue
        moves[node["id"]]={}
        for p in range(1,5):
            links=[node["roadLinks"][i] for i in node["trafficLight"]["lightphases"][p]["availableRoadLinks"]]
            moves[node["id"]][p]=tuple(sorted({(f"{link['startRoad']}_{ll['startLaneIndex']}",link["endRoad"])
                for link in links if link["type"]!="turn_right" for ll in link["laneLinks"]}))
    comparisons=[]
    binding=[]
    future_errors=[]
    fingerprints=[]
    for row in summaries:
        if not row["label"].startswith("receive_"):
            continue
        c=row["condition"]
        case=NEW/"cases"/f"original_seed{row['seed']}_{row['name']}"
        with gzip.open(case/"network.csv.gz","rb") as file:
            fingerprints.append(dict(seed=row["seed"],label=row["label"],condition=c,
                                     network_sha256=hashlib.sha256(file.read()).hexdigest()))
        assert clock_hash(case)==clock_hash(OLD/"cases"/f"original_seed{row['seed']}_cache_{c}")
        for base in ("cache","crest_gru","receive_unlimited","receive_static"):
            ref=lookup[row["seed"],base,c]
            comparisons.append(dict(seed=row["seed"],label=row["label"],condition=c,reference=base,
                **{k:float(row[k])-float(ref[k]) for k in
                   ("completed_vehicles","mean_road_stopped_after_warmup","all_observed_vehicle_stopped_p95_s",
                    "max_demanded_red_s","continuous_spillback_lane_seconds")}))
        audits={(int(r["time_s"]),r["intersection"]):json.loads(r["audit_json"]) for r in rows(case/"receiving_audit.csv.gz") if int(r["time_s"])>=600}
        total=len(audits)
        changed=sum(a["receiving_changes_action"] for a in audits.values())
        constrained=sum(any(float(a["nominal_scores"][p])-d["score"]>1e-7 for p,d in a["phases"].items()) for a in audits.values())
        binding.append(dict(seed=row["seed"],label=row["label"],condition=c,decisions=total,
                            some_phase_storage_binding=constrained,storage_changes_action=changed,same_state_static_changes=0))
        if row["label"]!="receive_future":
            continue
        active=defaultdict(dict)
        intervals=defaultdict(list)
        for r in rows(case/"boundary_events.csv.gz"):
            road,t=r["road"],int(r["time_s"])
            for vehicle in json.loads(r["departed_ids"]):
                intervals[road].append((active[road].pop(vehicle),t))
            for vehicle in json.loads(r["entered_ids"]):
                active[road][vehicle]=t
        for road in active:
            intervals[road].extend((start,3600) for start in active[road].values())
        intervals={r:np.asarray(v,dtype=int).reshape(-1,2) for r,v in intervals.items()}
        errors=[]
        zero=[]
        static_changes=0
        for decision in rows(case/"decisions.csv.gz"):
            t=int(decision["time_s"])
            if t<600:
                continue
            raw=json.loads(decision["input_json"])
            audit=audits[t,raw["intersection"]]
            outgoing=[]
            for item in raw["outgoing"]:
                item=dict(item)
                if item["message"]:
                    item["message"]=Message(**item["message"])
                if item["previous_message"]:
                    item["previous_message"]=Message(**item["previous_message"])
                outgoing.append(Outgoing(**item))
            view=View(t,raw["intersection"],raw["phase"],raw["phase_elapsed"],tuple(tuple(q) for q in raw["queues"]),
                      tuple(outgoing),tuple(tuple(b) for b in raw["background"]))
            counts=audit["estimated_counts"]
            static_scores={p:rollout(view,links,counts,{r:[0.]*35 for r in counts},p)["score"]
                           for p,links in moves[view.intersection].items()}
            static_changes+=select(view,moves[view.intersection],static_scores)!=int(decision["action"])
            if t+35>=3600:
                continue
            for item in outgoing:
                if item.external_sink or not item.message:
                    continue
                periods=intervals.get(item.road,np.empty((0,2),dtype=int))
                actual=int(np.sum((periods[:,0]<=t)&(periods[:,1]>t)&(periods[:,1]<=t+35)))
                errors.append(abs(audit["forecast_departures"][item.road]-actual))
                zero.append(actual)
        binding[-1]["same_state_static_changes"]=static_changes
        future_errors.append(dict(seed=row["seed"],condition=c,observations=len(errors),forecast_mae=mean(errors),zero_departure_mae=mean(zero)))
        print("audited",row["seed"],c,static_changes,flush=True)
    write(RUN/"paired_control_differences.csv",comparisons)
    write(RUN/"receiving_binding.csv",binding)
    write(RUN/"cohort_forecast_errors.csv",future_errors)
    write(RUN/"trajectory_fingerprints.csv",fingerprints)
    identical=sum(len({r["network_sha256"] for r in fingerprints if r["seed"]==s and r["condition"]==c})==1
                  for s in ("11","42","1024") for c in CONDITIONS)
    model=json.loads((RUN/"model/model.json").read_bytes())
    text=["# CReST-B2 · 下游接收能力候选相位评估","",
          "新增三种候选相位评分，共45组一小时济南仿真，与前两轮60组封存运行比较。路网、原4365条需求、三个种子、延迟、检测区和相位时序相同。三种新评分均使用冻结的B1当前车辆数估计，区别为忽略总储车限制、只计当前空位、再计当前车辆未来驶出腾出的空间。","",
          f"未来驶出模型使用{model['training_samples']:,}条训练样本和{model['validation_samples']:,}条验证样本；验证误差选择的幅度为{model['compensation_scale']}，候选误差{model['validation_mae_by_scale']}。标签只计算决策时已在路车辆的离开，新驶入车辆不会在虚拟试算中重复制造空位。","",
          "## 1. 闭环结果","",
          "|延迟|方法|完成量|平均停驶车辆|累计停驶P95（秒）|最长有需求未获服务（秒）|连续回溢（车道·秒）|",
          "|---|---|---:|---:|---:|---:|---:|"]
    for c in CONDITIONS:
        for m in ("cache","crest_gru","receive_unlimited","receive_static","receive_future"):
            values=[mean(float(r[k]) for r in grouped[m,c]) for k in ("completed_vehicles","mean_road_stopped_after_warmup",
                    "all_observed_vehicle_stopped_p95_s","max_demanded_red_s","continuous_spillback_lane_seconds")]
            text.append(f"|{c}|{m}|{values[0]:.1f}|{values[1]:.2f}|{values[2]:.1f}|{values[3]:.1f}|{values[4]:.1f}|")
    text+=["","## 2. 未来接收预测带来的增量","",
           "下表为future减去同种子、同延迟对照后求均值，完成量正数表示多完成，P95正数表示长等待加重。","",
           "|延迟|对照|完成量差|P95差（秒）|","|---|---|---:|---:|"]
    for c in CONDITIONS:
        for baseline in ("crest_gru","receive_static","receive_unlimited"):
            subset=[r for r in comparisons if r["label"]=="receive_future" and r["condition"]==c and r["reference"]==baseline]
            text.append(f"|{c}|{baseline}|{mean(r['completed_vehicles'] for r in subset):+.1f}|{mean(r['all_observed_vehicle_stopped_p95_s'] for r in subset):+.1f}|")
    text+=["","## 3. 接收约束是否真的影响了选灯","",
           "|延迟|方法|决策数|至少一相位受储车限制|相对无储车限制改选|未来预测相对同状态静态空位改选|",
           "|---|---|---:|---:|---:|---:|"]
    for c in CONDITIONS:
        for m in ("receive_unlimited","receive_static","receive_future"):
            subset=[r for r in binding if r["condition"]==c and r["label"]==m]
            text.append(f"|{c}|{m}|{sum(r['decisions'] for r in subset)}|{sum(r['some_phase_storage_binding'] for r in subset)}|{sum(r['storage_changes_action'] for r in subset)}|{sum(r['same_state_static_changes'] for r in subset) if m=='receive_future' else '—'}|")
    text+=["","**各控制器相对自身零延迟的变化。** 用同种子配对后取均值，便于区分新评分本身的效果和消息滞后造成的损失。","",
           "|延迟|方法|完成量相对自身D0变化|P95相对自身D0变化（秒）|",
           "|---|---|---:|---:|"]
    for c in CONDITIONS[1:]:
        for m in ("crest_gru","receive_unlimited","receive_static","receive_future"):
            a=[float(lookup[s,m,c]["completed_vehicles"])-float(lookup[s,m,"D0"]["completed_vehicles"]) for s in ("11","42","1024")]
            b=[float(lookup[s,m,c]["all_observed_vehicle_stopped_p95_s"])-float(lookup[s,m,"D0"]["all_observed_vehicle_stopped_p95_s"]) for s in ("11","42","1024")]
            text.append(f"|{c}|{m}|{mean(a):+.1f}|{mean(b):+.1f}|")
    text+=["","## 4. 原需求闭环中的35秒未来驶出预测","",
           "模型预测与车辆边界事件中的当前在路车辆群比较，均在future自身轨迹上计量，避免将其他控制器轨迹当成反事实真值。","",
           "|延迟|未来模型MAE（辆）|零驶出假设MAE（辆）|","|---|---:|---:|"]
    for c in CONDITIONS:
        subset=[r for r in future_errors if r["condition"]==c]
        text.append(f"|{c}|{mean(r['forecast_mae'] for r in subset):.3f}|{mean(r['zero_departure_mae'] for r in subset):.3f}|")
    text+=["","## 5. 稳定性与范围","",
           "|方法|相对缓存完成量不降的非零延迟条件数|P95不增条件数|同时不退步|最坏条件均值完成量差|最坏条件均值P95增量|",
           "|---|---:|---:|---:|---:|---:|"]
    for m in ("crest_gru","receive_unlimited","receive_static","receive_future"):
        effects=[(mean(float(r["completed_vehicles"]) for r in grouped[m,c])-mean(float(r["completed_vehicles"]) for r in grouped["cache",c]),
                  mean(float(r["all_observed_vehicle_stopped_p95_s"]) for r in grouped[m,c])-mean(float(r["all_observed_vehicle_stopped_p95_s"]) for r in grouped["cache",c]))
                 for c in CONDITIONS[1:]]
        text.append(f"|{m}|{sum(a>=0 for a,b in effects)}/4|{sum(b<=0 for a,b in effects)}/4|{sum(a>=0 and b<=0 for a,b in effects)}/4|{min(a for a,b in effects):+.1f}|{max(b for a,b in effects):+.1f}|")
    text+=["",f"三种消融在{identical}/15个同种子同延迟组合中，全网逐秒记录完全一致。按相同状态回算的future与static动作差异，以及容量限制实际激活次数见上表；这些记录用于判断未来预测是否提供独立增量。",
           "", "新评分也改变零延迟控制，因此相对旧评分的收益要结合unlimited与static消融判断。现有需求已用于开发，种子共用发车文件，不是独立交通日。未来模型从原行为策略的轨迹学习，邻居对候选动作的反应尚未显式建模，接收量仍是道路总量近似。",
           "",("全部新增45组连续回溢均为零。本需求下对抑制回溢的作用仍缺少直接检验。" if
                all(float(r["continuous_spillback_lane_seconds"])==0 for r in summaries if r["label"].startswith("receive_")) else
                "连续回溢按空间连续排队判据独立报告。"),"",
           "[协议](../../../docs/experiment_007_protocol.md) · [105组汇总](combined_summary.csv) · [配对差](paired_control_differences.csv) · [接收约束与动作](receiving_binding.csv) · [未来驶出误差](cohort_forecast_errors.csv) · [运行核验](evaluation/verification.json)"]
    (RUN/"report.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    (RUN/"analysis_verification.json").write_text(json.dumps(dict(status="VERIFIED",new_runs=45,
        model_provenance=provenance,analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    (RUN/"progress.json").write_text(json.dumps(dict(status="VERIFIED",stage="ANALYSIS_COMPLETED",completed=45,planned=45)))
    print("Report",RUN/"report.md",flush=True)


if __name__=="__main__":
    main()
