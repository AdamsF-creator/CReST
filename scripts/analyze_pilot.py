"""Descriptive paired analysis. No p-value claims from three exploratory seeds."""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import json
import statistics
import sys
import gzip
import hashlib
import shutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from delayed_tsc.simulation import save_json, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--figures',action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    manifest = json.loads((run/'manifest.json').read_text())
    data = json.loads((run/'data_manifest.json').read_text())
    with (run/'summary.csv').open(encoding='utf-8') as f:
        summaries = list(csv.DictReader(f))
    derived = []
    config = json.loads((run/'config.json').read_text())
    for row in summaries:
        case = run/'cases'/(row['scenario']+'_seed'+row['seed']+'_'+row['name'])
        with gzip.open(case/'network.csv.gz','rt',encoding='utf-8',newline='') as f:
            trace = [r for r in csv.DictReader(f) if int(r['time_s'])>config['warmup_seconds']]
        row['entry_buffer_vehicle_seconds_after_warmup'] = sum(int(r['entry_buffer']) for r in trace)
        row['system_vehicle_seconds_after_warmup'] = sum(int(r['entry_buffer'])+int(r['active']) for r in trace)
        derived.append({k:row[k] for k in ('scenario','seed','name','entry_buffer_vehicle_seconds_after_warmup','system_vehicle_seconds_after_warmup')})
    with (run/'derived_metrics.csv').open('w',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(derived[0])); w.writeheader(); w.writerows(derived)
    paired, groups = [],defaultdict(list)
    base = {(r['scenario'],r['seed']):r for r in summaries if r['name']=='cache_D0'}
    for row in summaries:
        reference = base[(row['scenario'],row['seed'])]
        change = {k:float(row[k])-float(reference[k]) for k in (
            'mean_road_stopped_after_warmup','completed_vehicles','entry_buffer_at_end',
            'blocked_green_candidate_lane_seconds','entrance_stopped_road_seconds','all_observed_vehicle_stopped_p95_s',
            'entry_buffer_vehicle_seconds_after_warmup','system_vehicle_seconds_after_warmup')}
        paired.append({'scenario':row['scenario'],'seed':row['seed'],'condition':row['name'],**{'delta_'+k:v for k,v in change.items()}})
        groups[(row['scenario'],row['name'])].append(row)
    with (run/'paired_differences.csv').open('w',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)
    lines = ['# 实验001：邻居信息滞后机制探索结果','', '## Material Passport','',
        '- 类型：探索性仿真，规则控制器；没有训练本文新方法或九种RL基线。',
        '- 结果来源：'+manifest['run_id'],
        '- 状态：'+manifest['status']+'；完成 '+str(len(summaries))+' 组。',
        '- 按仿真/通信seed分组；不同轨迹数另列，逐秒、逐道路或逐消息记录不作为独立样本。',
        '- 原始路网不改；原始8000条需求有5条非法掉头路线，基准使用7995条合法记录；源文件完整保留。',
        '- 全部源文件、派生数据、源码及环境哈希见本运行目录。','',
        '## 汇总（同一场景、种子的D0配对比较）','',
        '正的停驶差值表示更差；正的完成差值表示完成更多。以下是探索性均值，不能当统计显著性结论。','',
        '| 需求 | 条件 | 种子数/不同轨迹数 | 平均路段停驶车辆 | 相对D0停驶变化 | 完成车辆 | 相对D0完成变化 | 终点入口积压 | 全系统存量车秒变化 | 同状态参考选灯不同率 | 阻塞绿灯候选车道秒 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    aggregates = []
    for (scenario,name),values in groups.items():
        mean = lambda key:statistics.mean(float(v[key]) for v in values)
        pairs = [p for p in paired if p['scenario']==scenario and p['condition']==name]
        dq = statistics.mean(p['delta_mean_road_stopped_after_warmup'] for p in pairs)
        dt = statistics.mean(p['delta_completed_vehicles'] for p in pairs)
        fingerprints = set()
        for value in values:
            trace = run/'cases'/(scenario+'_seed'+value['seed']+'_'+name)/'network.csv.gz'
            with gzip.open(trace,'rb') as f:
                fingerprints.add(hashlib.sha256(f.read()).hexdigest())
        unique = len(fingerprints)
        ds = statistics.mean(p['delta_system_vehicle_seconds_after_warmup'] for p in pairs)
        lines.append(f'| {scenario} | {name} | {len(values)}/{unique} | {mean("mean_road_stopped_after_warmup"):.2f} | {dq:+.2f} | {mean("completed_vehicles"):.1f} | {dt:+.1f} | {mean("entry_buffer_at_end"):.1f} | {ds:+.0f} | {mean("same_state_reference_action_disagreement_rate"):.2%} | {mean("blocked_green_candidate_lane_seconds"):.1f} |')
        aggregates.append({'scenario':scenario,'condition':name,'n':len(values),'delta_stopped':dq,'delta_completed':dt,
            'delta_system_vehicle_seconds':ds,'unique_network_trajectories':unique,'mean_disagreement':mean('same_state_reference_action_disagreement_rate')})
    lines += ['','## 该结果能说明什么','',
        '应分别检查：状态估计偏差、同一实际状态下相位改变、完整闭环交通表现。出现前两项不代表第三项必然变差。',
        '不同种子若生成完全相同的network轨迹（按解压内容哈希核对），仅证明确定性重现，不能当成多个有效独立样本。配置种子数与不同轨迹数分别列出；后续正式研究需改变需求实现或随机通信轨迹，并按相应独立单位评价。',
        '相同需求及仿真种子在不同信息条件下配对；一旦动作不同，后续真实交通状态也会不同，不能把不同运行的同一时刻误称为同一状态。',
        '参考评分损失只是该探针规则的分数，不是最优未来回报。阻塞绿灯候选/入口停驶是明确定义的代理指标，不是严格排除其他原因的回溢因果鉴定。',
        'cache_D0利用准确及时的累计计数重建道路总量，不知道全路段空间分布；它不是最优上界。',
        '保守ledger及local_only可能优于、等于或劣于缓存；必须结合完成量、入口积压和长等待共同解释，不能只挑排队下降。',
        '全系统存量车秒为热身后逐秒(在途车辆+入口缓冲车辆)之和，在固定到达需求下反映车辆滞留，包含尚未完成行程；不是扣除自由流时间后的标准延误。路网内停驶时间不包含入口缓冲等待，故另外报告入口车秒与终点积压。',
        '消息phase_elapsed在相位0期间表示距上次有效绿灯开始的时间，本轮未用该字段选灯；后续相位预测前必须更正，详见interface_semantics_v1。',
        '原生5秒相位0允许右转，不是真实黄灯/全红的完整模拟。100米进口检测区、20米出口检测区为当前假设。',
        '30秒固定链路延迟属于压力测试，不能当普通专线的典型延迟。所有场景仍在仿真器内，不能直接外推现实收益。','',
        '## 下一步证据','',
        '逐一检查 event_examples.json 与同一时刻的消息/计数/决策，选取增长、疏通、低影响的代表性事件；再针对失效机制增加通用历史模型、RDC和更强交通基线。',
        '本轮没有本文完整方案，更没有证明它优于九种RL方法。','',
        '原始证据：[summary.csv](summary.csv)、[paired_differences.csv](paired_differences.csv)、[verification.json](verification.json)。']
    if manifest['smoke_only']:
        lines.insert(2,'**仅短程工程验收，禁止解释为交通效果结果。**')
    (run/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(run/'descriptive_aggregates.json',aggregates)
    if args.figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        output = ROOT/'figures'/run.name
        output.mkdir(parents=True,exist_ok=True)
        fig,axes = plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
        for ax,scenario in zip(axes,('low','original','pulse')):
            subset = [a for a in aggregates if a['scenario']==scenario and a['condition'].startswith('cache_D')]
            subset.sort(key=lambda a:int(a['condition'].split('_D')[1]))
            ax.axhline(0,color='grey',linewidth=0.7)
            ax.plot([int(a['condition'].split('_D')[1]) for a in subset],[a['delta_stopped'] for a in subset],marker='o')
            ax.set(title=scenario,xlabel='Fixed link delay (s)',ylabel='Change in mean stopped vehicles vs D0')
        fig.suptitle('Fixed-demand heuristic probe; duplicate seed trajectories are not independent samples')
        fig.savefig(output/'delay_vs_stopped.png',dpi=180)
        fig.savefig(output/'delay_vs_stopped.svg')
        plt.close(fig)
        fig,axes = plt.subplots(2,3,figsize=(13,6.5),constrained_layout=True)
        for column,scenario in enumerate(('low','original','pulse')):
            subset = [a for a in aggregates if a['scenario']==scenario and a['condition'].startswith('cache_D')]
            subset.sort(key=lambda a:int(a['condition'].split('_D')[1]))
            x = [int(a['condition'].split('_D')[1]) for a in subset]
            for row,key,label in ((0,'delta_completed','Completed vehicles vs D0 (higher is better)'),
                                   (1,'delta_system_vehicle_seconds','System vehicle-seconds vs D0 (lower is better)')):
                ax = axes[row,column]
                ax.axhline(0,color='grey',linewidth=0.7)
                ax.plot(x,[a[key] for a in subset],marker='o')
                ax.set(xlabel='Fixed link delay (s)',ylabel=label)
                if row==0:
                    ax.set_title(scenario)
        fig.suptitle('Exploratory heuristic: throughput and total system retention must be read together')
        fig.savefig(output/'delay_vs_throughput_and_system_retention.png',dpi=180)
        fig.savefig(output/'delay_vs_throughput_and_system_retention.svg')
        plt.close(fig)
    reportcopy = ROOT/'reports'/('experiment_001_'+run.name+'.md')
    reportcopy.parent.mkdir(parents=True,exist_ok=True)
    copied = (run/'report.md').read_text(encoding='utf-8')
    for name in ('summary.csv','paired_differences.csv','verification.json'):
        copied = copied.replace('('+name+')','(../results/experiment_001/'+run.name+'/'+name+')')
    reportcopy.write_text(copied,encoding='utf-8')
    source_dir = run/'postprocessing_code'
    source_dir.mkdir(exist_ok=True)
    source_hashes = {}
    for name in ('analyze_pilot.py','verify_run.py','plot_event_examples.py','diagnose_events.py','finalize_project.py','seal_run.py'):
        p = ROOT/'scripts'/name
        if p.exists():
            shutil.copy2(p,source_dir/name)
            source_hashes[name] = sha(p)
    save_json(run/'postprocessing_provenance.json',{'analysis_script_sha256':sha(Path(__file__)),
        'verification_script_sha256':sha(ROOT/'scripts/verify_run.py'),'run_id':run.name,
        'postprocessing_python':sys.executable,'python_version':sys.version,'saved_postprocessing_scripts':source_hashes})
    print(json.dumps({'report':str(run/'report.md'),'rows':len(summaries),'groups':len(aggregates)}))


if __name__=='__main__':
    main()
