"""Development comparison of the validation-frozen GRU and sealed B0 controls."""
import csv
import gzip
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from delayed_tsc.core import Message,Outgoing,estimated_count

RUN=ROOT/"results/experiment_006/b1_jinan_v1"
NEW=RUN/"evaluation"
OLD=ROOT/"results/experiment_005/b0_jinan_pilot_v1"
METHODS=("cache","ledger","crest_linear","crest_gru")
CONDITIONS=("D0","D5","D10","D30","R0_10")


def rows(path):
    opening=gzip.open if path.suffix==".gz" else open
    with opening(path,"rt",encoding="utf-8",newline="") as file:
        yield from csv.DictReader(file)


def csvsave(path,data):
    with path.open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def clock_hash(path):
    h=hashlib.sha256()
    for r in rows(path):
        h.update(json.dumps([r[k] for k in ("road","sequence","sampled_at","sent_at","arrived_at")]).encode())
    return h.hexdigest()


def main():
    os.environ["CREST_GRU_MODEL"]=str(RUN/"model")
    assert json.loads((NEW/"verification.json").read_bytes())["status"]=="VERIFIED"
    assert json.loads((OLD/"verification.json").read_bytes())["status"]=="VERIFIED"
    model=json.loads((RUN/"model/model.json").read_bytes())
    provenance=json.loads((NEW/"model_provenance.json").read_bytes())
    assert provenance["metadata_sha256"]==hashlib.sha256((RUN/"model/model.json").read_bytes()).hexdigest()
    assert provenance["weights_sha256"]==hashlib.sha256((RUN/"model/weights.npz").read_bytes()).hexdigest()
    meta=json.loads((RUN/"learning_data.json").read_bytes())
    cfg=json.loads((NEW/"config.json").read_bytes())
    oldcfg=json.loads((OLD/"config.json").read_bytes())
    for key in cfg:
        if key not in ("conditions",):
            assert cfg[key]==oldcfg[key],key
    for name,h in meta["demand_files"].items():
        assert hashlib.sha256((RUN/name).read_bytes()).hexdigest()==h
    data=list(rows(OLD/"summary.csv"))+list(rows(NEW/"summary.csv"))
    assert len(data)==60
    groups=defaultdict(list)
    for r in data:
        r["condition"]=r["name"][len(r["method"])+1:]
        source=NEW if r["method"]=="crest_gru" else OLD
        case=source/"cases"/f"original_seed{r['seed']}_{r['name']}"
        r["system_vehicle_seconds"]=sum(int(x["active"])+int(x["entry_buffer"]) for x in rows(case/"network.csv.gz") if int(x["time_s"])>600)
        groups[r["method"],r["condition"]].append(r)
    lookup={(r["seed"],r["method"],r["condition"]):r for r in data}
    differences=[]
    common=defaultdict(list)
    flow_samples=0
    for r in data:
        if r["method"]!="crest_gru":
            continue
        condition=r["condition"]
        case=NEW/"cases"/f"original_seed{r['seed']}_{r['name']}"
        basecase=OLD/"cases"/f"original_seed{r['seed']}_cache_{condition}"
        assert clock_hash(case/"messages.csv.gz")==clock_hash(basecase/"messages.csv.gz")
        for baseline in METHODS[:3]:
            ref=lookup[r["seed"],baseline,condition]
            keys=("completed_vehicles","all_observed_vehicle_stopped_p95_s","mean_road_stopped_after_warmup",
                  "continuous_spillback_lane_seconds","max_demanded_red_s","system_vehicle_seconds")
            differences.append(dict(seed=r["seed"],condition=condition,baseline=baseline,
                                    **{k:float(r[k])-float(ref[k]) for k in keys}))
        truth={(int(x["time_s"]),x["road"]):int(x["vehicles"]) for x in rows(case/"counters.csv.gz")
               if int(x["time_s"])>=600 and int(x["time_s"])%35==0}
        saved={(int(x["time_s"]),x["road"]):float(x["estimated_count"]) for x in rows(case/"state_errors.csv.gz") if int(x["time_s"])>=600}
        for decision in rows(case/"decisions.csv.gz"):
            t=int(decision["time_s"])
            if t<600:
                continue
            for item in json.loads(decision["input_json"])["outgoing"]:
                if item["external_sink"] or item["message"] is None:
                    continue
                item["message"]=Message(**item["message"])
                if item.get("previous_message"):
                    item["previous_message"]=Message(**item["previous_message"])
                obj=Outgoing(**item)
                actual=truth[t,obj.road]
                for method in METHODS:
                    prediction=estimated_count(obj,method,t)
                    common[r["seed"],condition,method].append(abs(prediction-actual))
                    if method=="crest_gru":
                        assert abs(prediction-saved[t,obj.road])<1e-4
                flow_samples+=1
    csvsave(RUN/"paired_control_differences.csv",differences)
    errors=[dict(seed=s,condition=c,method=m,observations=len(v),mae=mean(v)) for (s,c,m),v in common.items()]
    csvsave(RUN/"common_state_errors.csv",errors)
    csvsave(RUN/"combined_summary.csv",data)
    report=["# CReST-B1 · 灯态感知GRU的同条件对照","",
            "本轮以另外重采样的6份需求训练、2份需求选择模型，在原济南12路口、4365条需求上新增15组完整运行，与上轮45组封存对照比较。每组一小时，前600秒热身；延迟、三个种子、控制器、检测区和信号时序完全沿用上轮。","",
            "## 1. 学习与信息边界","",
            f"模型为两步22维输入、16维GRU，训练样本{model['training_samples']:,}条、验证{model['validation_samples']:,}条。验证集选择的补偿系数为{model['compensation_scale']}；各候选验证MAE为 {model['validation_mae_by_scale']}。PyTorch与NumPy推理最大绝对差为{model['numpy_torch_max_error']:.8f}。",
            "",
            "输入使用两条已到达历史消息中的灯态、持续时间、车道检测队列和累计驶出，以及本地实际进入量与静态连接。当前远端驶出量只作训练标签和离线真值。训练模型和补偿系数在闭环运行前锁定。本次原济南需求已用于此前开发，结果按开发性对照解释。","",
            "## 2. 闭环结果","",
            "|延迟|方法|完成行程|平均路段停驶车辆|累计停驶P95（秒）|最长有需求未获服务（秒）|连续回溢（车道·秒）|",
            "|---|---|---:|---:|---:|---:|---:|"]
    for c in CONDITIONS:
        for m in METHODS:
            subset=groups[m,c]
            vals=[mean(float(r[k]) for r in subset) for k in
                  ("completed_vehicles","mean_road_stopped_after_warmup","all_observed_vehicle_stopped_p95_s",
                   "max_demanded_red_s","continuous_spillback_lane_seconds")]
            report.append(f"|{c}|{m}|{vals[0]:.1f}|{vals[1]:.2f}|{vals[2]:.1f}|{vals[3]:.1f}|{vals[4]:.1f}|")
    report+=["","## 3. GRU相对旧状态缓存和上一版本的变化","",
             "|延迟|相比方法|完成量变化（辆）|停驶P95变化（秒）|系统存量车秒变化|",
             "|---|---|---:|---:|---:|"]
    for c in CONDITIONS[1:]:
        for m in ("cache","crest_linear"):
            subset=[r for r in differences if r["condition"]==c and r["baseline"]==m]
            report.append(f"|{c}|{m}|{mean(r['completed_vehicles'] for r in subset):+.1f}|{mean(r['all_observed_vehicle_stopped_p95_s'] for r in subset):+.1f}|{mean(r['system_vehicle_seconds'] for r in subset):+.0f}|")
    report+=["","**跨延迟条件的稳定性。** 以下相对同条件旧缓存，按四个非零延迟各自的三种子配对均值计数。","",
             "|方法|完成量不下降的条件数|P95不增加的条件数|两者同时不退步|最坏完成量差（辆）|最大P95增量（秒）|",
             "|---|---:|---:|---:|---:|---:|"]
    for m in ("crest_linear","crest_gru"):
        effects=[]
        for c in CONDITIONS[1:]:
            refs=groups["cache",c]
            tested=groups[m,c]
            effects.append((mean(float(r["completed_vehicles"]) for r in tested)-mean(float(r["completed_vehicles"]) for r in refs),
                            mean(float(r["all_observed_vehicle_stopped_p95_s"]) for r in tested)-mean(float(r["all_observed_vehicle_stopped_p95_s"]) for r in refs)))
        report.append(f"|{m}|{sum(a>=0 for a,b in effects)}/4|{sum(b<=0 for a,b in effects)}/4|{sum(a>=0 and b<=0 for a,b in effects)}/4|{min(a for a,b in effects):+.1f}|{max(b for a,b in effects):+.1f}|")
    report+=["","再查看各种子，避免条件均值掩盖个别退步。相对缓存的12个非零延迟配对中："]
    for m in ("crest_linear","crest_gru"):
        effects=[(float(lookup[s,m,c]["completed_vehicles"])-float(lookup[s,"cache",c]["completed_vehicles"]),
                  float(lookup[s,m,c]["all_observed_vehicle_stopped_p95_s"])-float(lookup[s,"cache",c]["all_observed_vehicle_stopped_p95_s"]))
                 for s in ("11","42","1024") for c in CONDITIONS[1:]]
        report.append(f"- {m} 最坏完成量差为{min(a for a,b in effects):+.0f}辆，最大P95增量{max(b for a,b in effects):+.1f}秒。")
    report+=["","## 4. 在GRU控制器同一轨迹上复算四种估计","",
             "|延迟|缓存MAE|台账MAE|线性B0 MAE|GRU B1 MAE|","|---|---:|---:|---:|---:|"]
    for c in CONDITIONS:
        vals=[mean(r["mae"] for r in errors if r["condition"]==c and r["method"]==m) for m in METHODS]
        report.append("|"+c+"|"+"|".join(f"{v:.3f}" for v in vals)+"|")
    report+=["","## 5. 核验与解释边界","",
             f"- 新增15组完整运行通过独立消息、计数、检测区、动作和回溢复核；另核对{flow_samples:,}个执行估计。每个种子的零延迟全网记录与原缓存组逐字节一致。随机和固定延迟的发送/到达流与对照匹配。",
             "- 同条件下只替换了驶出预测器。模型是监督学习，信号仍由共同接收空间评分规则选取，未引入强化学习。",
             "- 本轮改进将采样灯态、持续时间和当前检测队列用于预测，可降低跨灯态恒定速率外推的误差。其控制收益仍由共同评分规则决定，估计变准不能直接保证选灯改善。",
             "- 不同需求实现先划分再切窗口；训练需求复用相同路线模板，结果只检验本路网的需求变化。原测试需求已用于前期诊断，后续须增加未用于开发的交通需求与拥堵场景。",
             "- 所有车辆数MAE都需要结合实际动作后果解释。服务时钟并不等于个人等待时间或严格公平保证。若本轮连续回溢仍全为零，则对缓解回溢的作用没有直接证据。",
             "", "[协议](../../../docs/experiment_006_protocol.md) · [稳定性比较口径](../../../docs/experiment_006_analysis_plan.md) · [模型与验证选择](model/model.json) · [学习数据核验](learning_audit.json) · [60组汇总](combined_summary.csv) · [逐种子配对差](paired_control_differences.csv) · [同状态误差](common_state_errors.csv) · [新增运行核验](evaluation/verification.json)"]
    (RUN/"report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    (RUN/"analysis_verification.json").write_text(json.dumps(dict(status="VERIFIED",audited_estimates=flow_samples,
                matched_delay_streams=True,weights_sha256=model["weights_sha256"],
                analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    print("Report",RUN/"report.md",flush=True)


if __name__=="__main__":
    main()
