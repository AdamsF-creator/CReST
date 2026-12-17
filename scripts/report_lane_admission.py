"""Paired checks and report for NY lane admission calibration."""
import csv
import gzip
import hashlib
import json
import statistics
from pathlib import Path
from measure_lane_admission import RUN, OLD, PRE

DELAYS = ("D0","D5","D10","D30","R0_10")
METHODS = ("old_b2","entry_future","entry_calibrated")
LABEL = dict(old_b2="旧方案 B2",entry_future="上一轮邻居增强版",entry_calibrated="本轮分车道标定版")
SEEDS = (11,42,1024)
EVAL = RUN/"evaluation"


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as file:
        return list(csv.DictReader(file))


def write_csv(name,rows):
    with (RUN/name).open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def formal_metrics():
    assert read_json(EVAL/"verification.json")==dict(status="VERIFIED",verified_cases=15,failures=[])
    for run in (PRE,OLD):
        assert read_json(run/"evaluation/verification.json")["status"]=="VERIFIED"
        assert read_json(run/"evaluation/data_manifest.json")["datasets"]==read_json(EVAL/"data_manifest.json")["datasets"]
        other=read_json(run/"evaluation/config.json")
        for k,v in read_json(EVAL/"config.json").items():
            if k not in ("experiment","conditions"):
                assert v==other[k],(run,k)
    assert digest(RUN/"context.json")==read_json(RUN/"frozen.json")["context_sha256"]
    out={}
    def add(method,delay,seed,row,waiting):
        assert int(row["planned_vehicles"])==15841 and int(row["simulation_seconds"])==3600
        out[method,delay,seed]=dict(method=method,delay=delay,seed=seed,completed=int(row["completed_vehicles"]),
            spillback=int(float(row["continuous_spillback_lane_seconds"])),p95_stopped_s=float(row["all_observed_vehicle_stopped_p95_s"]),
            mean_stopped_plus_buffer=waiting,final_entry_buffer=int(row["entry_buffer_at_end"]),
            max_demanded_red_s=int(float(row["max_demanded_red_s"])))
    for row in read_csv(OLD/"combined_summary.csv"):
        if row["kind"] in METHODS[:2]:
            add(row["kind"],row["condition"],int(row["seed"]),row,float(row["mean_stopped_plus_buffer_after_warmup"]))
    for seed in SEEDS:
        for delay in DELAYS:
            case=EVAL/"cases"/f"original_seed{seed}_cal_{delay}"
            result=read_json(case/"summary.json")
            verified=read_json(case/"independent_verification.json")
            assert verified["result"]["status"]=="VERIFIED"
            assert verified["evidence_sha256"]["summary.json"]==digest(case/"summary.json")
            with gzip.open(case/"network.csv.gz","rt",newline="") as f:
                trace=list(csv.DictReader(f))
            assert [int(r["time_s"]) for r in trace]==list(range(1,3601))
            assert int(trace[-1]["completed"])==result["completed_vehicles"]
            assert sum(int(trace[-1][k]) for k in ("active","entry_buffer","completed"))==15841
            assert sum(int(r["continuous_spillback_lanes"]) for r in trace[600:])==result["continuous_spillback_lane_seconds"]
            waiting=statistics.mean(int(r["road_stopped"])+int(r["entry_buffer"]) for r in trace[600:])
            add(METHODS[2],delay,seed,result,waiting)
    assert len(out)==45
    write_csv("control_runs.csv",list(out.values()))
    return out


def report():
    runs=formal_metrics()
    measure=read_json(RUN/"measurement/original_high_D10/verification.json")
    ratios=read_json(RUN/"context.json")["blocked_rate_ratios"]
    stats=read_csv(RUN/"admission_statistics.csv")
    high={ (int(r["lane_index"]),int(r["initially_stopped"])):r for r in stats if r["split"]=="original_high" and r["opportunity"]=="3" }
    validation=[r for r in stats if r["split"]=="validation" and r["initially_stopped"]=="1" and r["opportunity"]=="3"]
    n=sum(int(r["windows"]) for r in validation)
    rmse=[(sum(float(r[k+"_squared_error_sum"]) for r in validation)/n)**.5 for k in ("old","new")]
    def mean(method,delay,key):
        return statistics.mean(row[key] for (m,d,s),row in runs.items() if m==method and (delay=="ALL" or d==delay))
    effects=[]
    for seed in SEEDS:
        for delay in DELAYS:
            for other in METHODS[:2]:
                new,old=runs[METHODS[2],delay,seed],runs[other,delay,seed]
                effects.append(dict(seed=seed,delay=delay,compared_to=other,
                    completed_difference=new["completed"]-old["completed"],spillback_difference=new["spillback"]-old["spillback"],
                    joint_gain=new["completed"]>old["completed"] and new["spillback"]<old["spillback"]))
    write_csv("paired_differences.csv",effects)
    wins={}
    for other in METHODS[:2]:
        wins[other]=[d for d in DELAYS if mean(METHODS[2],d,"completed")>mean(other,d,"completed")
                     and mean(METHODS[2],d,"spillback")<mean(other,d,"spillback")]
    data=["# 纽约高需求实验010 · 入口有停驶车时还能接进几辆",
          "", "## 实测进车", "",
          f"使用上一轮邻居增强版的原始纽约高需求轨迹（固定10秒延迟、种子11）回放信号灯。按车辆ID核对了 {measure['matched_internal_entries']:,} 次内部道路进车。单车可以经过多条路，路内换道不会重复计入。全网覆盖 {measure['lanes']:,} 条内部接收车道，每条车道有599个完整的5秒统计窗（600至3595秒）。",
          "", "下表只看有放行机会的窗口。窗口起点至少一条通往该车道的来向车道为绿灯、停止线前20米内有停驶车，且该相位已维持至少5秒。看下游入口20米内有没有停驶车，再数随后5秒进入该车道的实际车辆。表中车道编号与路网文件一致。",
          "", "|接收车道编号|有停驶车的窗口数|实际进车数|平均每100个已堵窗口进入几辆|畅通时每100窗进入几辆|已堵时至少进1辆的窗口比例|",
          "|---|---:|---:|---:|---:|---:|"]
    for lane in range(3):
        row,clear=high[lane,1],high[lane,0]
        data.append(f"|{lane}|{int(row['windows']):,}|{row['actual_entered']}|{100*float(row['mean_per_5s']):.2f}|{100*float(clear['mean_per_5s']):.2f}|{100*float(row['p_any']):.2f}%|")
    committed={(int(r["lane_index"]),int(r["initially_stopped"])):r for r in read_csv(RUN/"committed_vehicle_audit.csv")}
    data+=["","### 只数已经选定目标车道、正在穿越路口的车辆","",
           "为区分车道无人选择和有车却进不去，参数冻结后在同一条高需求轨迹上另作诊断。每5秒读取路口连接段上的车辆及其已确定的目标车道，观察它在随后5秒能否真正进入。此诊断可包含红灯前已放入路口的车辆，与上表的绿灯来向排队窗口取样条件不同。仅用于解释，不作为控制器实时输入。",
           "","|车道编号|已堵且有明确来车的车道窗口数|已堵时车辆观测次数|其中5秒内进车数|已堵时5秒内进入比例|畅通时5秒内进入比例|",
           "|---|---:|---:|---:|---:|---:|"]
    for lane in range(3):
        stopped,clear=committed[lane,1],committed[lane,0]
        entered=int(stopped["entered_within_5s"])
        count=int(stopped["vehicle_window_exposures"])
        baseline=int(clear["entered_within_5s"])/int(clear["vehicle_window_exposures"])
        data.append(f"|{lane}|{int(stopped['exposed_lane_windows']):,}|{count:,}|{entered:,}|{entered/count:.2%}|{baseline:.2%}|")
    data+=["","同一辆车如果连续几个窗口停在路口，会在每个窗口重新计一次，因此这是车辆在某次观测后5秒内进入的比例。三类车道在入口有停驶车辆时均出现大幅下降。0号车道在粗略的绿灯分组中堵与不堵差异很小，但当车辆确已选定该车道时差异很大；选择什么作为放行需求的分母，会直接影响接收率的解释。[连接段逐组计数](committed_vehicle_audit.csv)"]
    data+=["","此处的进车量同时受车辆打算走哪条车道、路口内行驶时间、车道阻塞和上游排队影响。同一来向车流可能有多个合法目标车道。即使有绿灯和排队，也不能假设每条接收车道都有车等着进入。其他机会类别和每条具体车道的0至15辆计数分布见[逐车道明细](observed_per_lane_original_high.csv)。",
           "", "## 如何改估计", "",
           "使用纽约高需求原始路线模板的六份重采样仿真来标定，两份单独验证。训练需求规模为原需求的0.7、1.0和1.3倍，各两份，发车时间也有扰动。上述原始高需求轨迹仅用于展示和对比。按车道编号估计有稳定放行机会时，入口已堵与畅通的平均进车数之比。训练样本做池化平滑，并把系数限制在0到1。",
           "", "上一轮对三条车道一律按畅通参考速率的10%估算受阻接收率。本轮三个系数依次为 "+ "、".join(f"{r:.2%}" for r in ratios)+"。畅通参考速率仍为每秒0.5辆。入口受阻概率介于0和1时在两种速率间线性插值。外部出口保留原处理。旧预测器、选灯规则、路段总储车限制和目标车道份额保持一致。",
           "", "0号车道的训练样本中，已堵组的平均进车量高于畅通组，因此触及100%上限。原始高需求轨迹上，两组平均进车量都很低。这一系数只表示模型不再额外打折，不能解释为该车道总能按每秒0.5辆进车。",
           "",f"另以已堵且有机会的 {n:,} 个验证窗口作描述性核对。把满额供给预算直接当成5秒内实际进车数时，旧映射的均方根误差为 {rmse[0]:.3f} 辆，新映射为 {rmse[1]:.3f} 辆。这项诊断没有代入上游实际车辆请求及路段空位，不能替代完整控制器的闭环比较。[分层统计](admission_statistics.csv)",
           "", "## 交通结果", "",
           "沿用196个纽约路口、15,841条出行需求、3600秒仿真和600秒热身。每种方案有五种通信延迟和三个种子。旧两种方案复用已核验的30组结果，新方案的15组全部重新仿真和核验。完成行程为整次仿真累计，回溢统计热身后每秒发生连续排队回溢的车道数。", "",
           "|控制方案|平均完成行程（辆）↑|平均回溢（车道·秒）↓|平均道路停驶及入口排队车辆↓|停驶时间P95（秒）↓|",
           "|---|---:|---:|---:|---:|"]
    for m in METHODS:
        data.append(f"|{LABEL[m]}|{mean(m,'ALL','completed'):,.1f}|{mean(m,'ALL','spillback'):,.1f}|{mean(m,'ALL','mean_stopped_plus_buffer'):,.1f}|{mean(m,'ALL','p95_stopped_s'):,.1f}|")
    data+=["","|延迟|新方案完成（辆）|新方案回溢（车道·秒）|相对B2：完成差 / 回溢差|相对邻居增强版：完成差 / 回溢差|",
           "|---|---:|---:|---:|---:|"]
    def delta(other,d,key):
        return mean(METHODS[2],d,key)-mean(other,d,key)
    for d in (*DELAYS,"ALL"):
        deltas=[f"{delta(m,d,'completed'):+,.1f} / {delta(m,d,'spillback'):+,.1f}" for m in METHODS[:2]]
        data.append(f"|{d}|{mean(METHODS[2],d,'completed'):,.1f}|{mean(METHODS[2],d,'spillback'):,.1f}|"+ "|".join(deltas)+"|")
    data+=["","固定延迟单位为秒，R0_10表示每包随机0–10秒。逐条件表先对三个种子求均值。ALL为五个条件的等权均值。停驶时间P95未完整计及尚未进入路网的等待，表中另列含入口缓冲的车辆数。",
           "", "## 是否同时实现两个目标", ""]
    for m in METHODS[:2]:
        ds=wins[m]
        joint=delta(m,"ALL","completed")>0 and delta(m,"ALL","spillback")<0
        data.append(f"- 相对{LABEL[m]}，五种条件平均完成量变化 {delta(m,'ALL','completed'):+,.1f} 辆，回溢变化 {delta(m,'ALL','spillback'):+,.1f} 车道·秒。平均结果{'同时改善两项指标' if joint else '未同时改善两项指标'}。逐条件同时改善 {len(ds)}/5"+(f"（{', '.join(ds)}）。" if ds else "。"))
    replay=read_json(RUN/"same_input_check.json")
    data+=["",f"另取固定10秒延迟的原轨迹，抽32个路口，对热身后 {replay['matched_original_actions']:,} 次决策重算。三个系数恢复为10%时，所有候选相位得分和选灯均与旧日志完全一致。改用标定系数后有 {replay['changed_actions_at_fitted_rates']} 次改选。这是同一输入下参数确实能影响动作的检查；整网收益以上方完整闭环运行衡量。[复算记录](same_input_check.json)"]
    if not wins["old_b2"] and not wins["entry_future"]:
        data+=["","本轮保留B2作为强基准。结果提示应把两个问题分开估计：哪些车实际要进指定车道，以及这些车在接下来几秒能否进入。0号车道的两种取样结果差异最大，值得优先检验。当前实验同时替换了三个系数，不能从整网退化量断定由某一条车道单独造成。"]
    data+=["","三个种子共享同一份出行需求，结果只描述这一纽约开发场景。标定测到的有效通过量混有车道选择和需求效应，固定份额与畅通参考速率仍是近似。区分供给受限与车辆未选该车道，需继续追踪有明确接收车道的到达请求和实际通过量。",
           "", "![各延迟下相对两种旧方案的完成量和回溢变化](control_differences.png)",
           "", "[实验协议](../../../docs/experiment_010_protocol.md) · [45组逐次结果](control_runs.csv) · [逐种子配对](paired_differences.csv) · [独立核验](evaluation/verification.json)"]
    (RUN/"report.md").write_text("\n".join(data)+"\n",encoding="utf-8")
    artifacts=["report.md","admission_statistics.csv","paired_differences.csv","control_runs.csv","same_input_check.json",
               "committed_vehicle_audit.csv","observed_per_lane_original_high.csv","observed_per_lane_validation.csv",
               "observed_per_lane_train.csv","frozen.json","evaluation/verification.json"]
    (RUN/"analysis_verification.json").write_text(json.dumps(dict(status="VERIFIED",new_cases=15,reused_cases=30,
        jointly_better_delay_conditions=wins,artifact_sha256={p:digest(RUN/p) for p in artifacts}),indent=2))
    print("\n".join(data[-5:-3]))
    print("VERIFIED",RUN/"report.md")


if __name__=="__main__":
    report()
