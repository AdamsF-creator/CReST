"""Descriptive, controller-matched analysis of experiment002; no significance claims."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from delayed_tsc.realworld import save_json,sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--figures',action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    manifest = json.loads((run/'manifest.json').read_text())
    config = json.loads((run/'config.json').read_text())
    provenance = json.loads((run/'data_manifest.json').read_text())
    with (run/'summary.csv').open(encoding='utf-8') as f:
        summaries = list(csv.DictReader(f))
    base_name = {'probe':'probe_D0','max_pressure':'MP_D0','fixed_time':'FT_D0'}
    base = {(r['controller'],r['seed']):r for r in summaries if r['name']==base_name[r['controller']]}
    fingerprints = {}
    diagnostic_stream = gzip.open(run/'derived_neighbor_queue_errors.csv.gz','wt',encoding='utf-8',newline='',compresslevel=1)
    diagnostic_writer = csv.DictWriter(diagnostic_stream,fieldnames=['condition','seed','time_s','observer','road','aoi_s','true_detector_queue','cached_detector_queue','absolute_queue_error','used_field'])
    diagnostic_writer.writeheader()
    for row in summaries:
        case = run/'cases'/('original_seed'+row['seed']+'_'+row['name'])
        with gzip.open(case/'network.csv.gz','rt',encoding='utf-8',newline='') as f:
            text = f.read()
        fingerprints[(row['seed'],row['name'])] = hashlib.sha256(text.encode()).hexdigest()
        trace = [r for r in csv.DictReader(text.splitlines()) if int(r['time_s'])>config['warmup_seconds']]
        row['system_vehicle_seconds_after_warmup'] = sum(int(r['active'])+int(r['entry_buffer']) for r in trace)
        row['entry_buffer_vehicle_seconds_after_warmup'] = sum(int(r['entry_buffer']) for r in trace)
        timely_queues = {}
        with gzip.open(case/'counters.csv.gz','rt',encoding='utf-8',newline='') as f:
            for count in csv.DictReader(f):
                t = int(count['time_s'])
                if t>=config['warmup_seconds'] and t%config['decision_seconds']==0:
                    timely_queues[(t,count['road'])] = sum(json.loads(count['detector_queue']))
        absolute_errors = []
        tied_mp_changes = 0
        with gzip.open(case/'decisions.csv.gz','rt',encoding='utf-8',newline='') as f:
            for decision in csv.DictReader(f):
                t = int(decision['time_s'])
                if t<config['warmup_seconds']:
                    continue
                if (row['controller']=='max_pressure' and decision['action']!=decision['reference_action']
                        and float(decision['reference_score_loss'])==0):
                    tied_mp_changes += 1
                view = json.loads(decision['input_json'])
                for item in view['outgoing']:
                    msg = item['message']
                    if item['external_sink'] or msg is None:
                        continue
                    truth = timely_queues[(t,item['road'])]
                    cached = sum(msg['detector_queues'])
                    error = abs(truth-cached)
                    absolute_errors.append(error)
                    used = 'detector_queues' if row['controller']=='max_pressure' else ('none' if row['controller']=='fixed_time' or row['method']=='local_only' else 'cumulative_departure_count')
                    diagnostic_writer.writerow({'condition':row['name'],'seed':row['seed'],'time_s':t,'observer':decision['intersection'],
                        'road':item['road'],'aoi_s':t-msg['sampled_at'],'true_detector_queue':truth,'cached_detector_queue':cached,
                        'absolute_queue_error':error,'used_field':used})
        row['mean_neighbor_detector_queue_absolute_error'] = statistics.mean(absolute_errors) if absolute_errors else 0
        row['tied_mp_changes'] = tied_mp_changes
    diagnostic_stream.close()
    metrics = ('completed_vehicles','entry_buffer_at_end','mean_road_stopped_after_warmup','system_vehicle_seconds_after_warmup',
               'continuous_spillback_lane_seconds','continuous_spillback_blocked_green_lane_seconds','all_observed_vehicle_stopped_p95_s')
    paired = []
    groups = defaultdict(list)
    for row in summaries:
        reference = base[(row['controller'],row['seed'])]
        pair = {'seed':row['seed'],'condition':row['name'],'controller':row['controller'],
            **{'delta_'+key:float(row[key])-float(reference[key]) for key in metrics}}
        paired.append(pair)
        groups[row['name']].append(row)
    with (run/'paired_differences.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    lines = ['# 实验002：济南真实背景数据的邻居信息滞后实验','', '## 实验范围','',
        '- 完成状态：'+manifest['status']+'；运行：'+run.name,
        '- 来源：CoLLMLight的济南12路口、62有向道路、4365条需求，路网与需求逐字节原样使用，未抽样、增流或改路线。',
        '- 54条行程在内部道路终止，沿用CityFlow的原始终点约定；完成量不等于全部通过研究区外边界的数量。',
        '- 每组3600秒，前600秒为热身；3个seed重复只做描述性比较，固定需求不是三个独立OD样本。',
        '- 三类控制：原解释性probe、检测区/通信条件下适配的MaxPressure、固定配时。未训练新模型，未声称严格复现原MP或已有RL结果。','',
        '## 结果总表','',
        '每个条件只与同控制器同seed的D0配对；表为均值，变化正负不表示统计显著。系统存量车秒包含入口缓冲，避免只统计已入网车辆。','',
        '| 条件 | seed数/不同网络轨迹 | 完成量 | 完成量相对同控制器D0变化 | 终点入口积压 | 平均路段停驶数 | 系统存量车秒变化 | 连续回溢车道秒 | 连续回溢受阻绿灯车道秒 | 同状态参考选灯不同率 | 实际AoI | 邻居队列平均绝对误差 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    aggregates = []
    for name,items in groups.items():
        mean = lambda key:statistics.mean(float(r[key]) for r in items)
        pairs = [r for r in paired if r['condition']==name]
        delta_tp = statistics.mean(r['delta_completed_vehicles'] for r in pairs)
        delta_system = statistics.mean(r['delta_system_vehicle_seconds_after_warmup'] for r in pairs)
        unique = len({fingerprints[(r['seed'],name)] for r in items})
        lines.append(f'| {name} | {len(items)}/{unique} | {mean("completed_vehicles"):.1f} | {delta_tp:+.1f} | {mean("entry_buffer_at_end"):.1f} | {mean("mean_road_stopped_after_warmup"):.2f} | {delta_system:+.0f} | {mean("continuous_spillback_lane_seconds"):.0f} | {mean("continuous_spillback_blocked_green_lane_seconds"):.0f} | {mean("same_state_reference_action_disagreement_rate"):.2%} | {mean("mean_message_age_at_decision_s"):.2f}s | {mean("mean_neighbor_detector_queue_absolute_error"):.3f} |')
        aggregates.append({'condition':name,'controller':items[0]['controller'],'n':len(items),'distinct_trajectories':unique,
            'mean_completed':mean('completed_vehicles'),'mean_queue':mean('mean_road_stopped_after_warmup'),
            'delta_completed':delta_tp,'delta_system_vehicle_seconds':delta_system,
            'mean_spillback_lane_seconds':mean('continuous_spillback_lane_seconds'),
            'mean_blocked_green_lane_seconds':mean('continuous_spillback_blocked_green_lane_seconds'),
            'mean_disagreement_rate':mean('same_state_reference_action_disagreement_rate'),
            'mean_aoi_s':mean('mean_message_age_at_decision_s'),
            'mean_neighbor_queue_abs_error':mean('mean_neighbor_detector_queue_absolute_error')})
    lines += ['','## 长等待与相位差异','',
        '停驶时间按车辆在本次仿真中已累计的停驶秒数计算，含结束时仍在途车辆。P95 表示约 95% 的车累计停驶时间未超过该值。连续红灯时长只在该进口车道有排队需求时累计。下表的停驶时间是各次运行 P95 的均值，红灯时长给出各次运行最大值的范围。','',
        '| 条件 | 累计停驶 P95（秒） | 有需求车道最长连续红灯（秒） |',
        '| --- | ---: | ---: |']
    for name,items in groups.items():
        waits = [int(r['max_demanded_red_s']) for r in items]
        span = str(min(waits)) if min(waits)==max(waits) else f'{min(waits)}–{max(waits)}'
        p95 = statistics.mean(float(r['all_observed_vehicle_stopped_p95_s']) for r in items)
        lines.append(f'| {name} | {p95:.1f} | {span} |')
    if 'MP_D30' in groups:
        mp = groups['MP_D30']
        changes = sum(int(r['same_state_reference_action_disagreements']) for r in mp)
        total = sum(int(r['decision_count_after_warmup']) for r in mp)
        ties = sum(r['tied_mp_changes'] for r in mp)
        lines += ['',f'最大压力控制 30 秒固定延迟下，{total} 次热身后决策中有 {changes} 次与同一时刻、同一交通状态下的及时消息参考选灯不同。其中 {ties} 次的两个相位按及时消息计算压力得分相同，{changes-ties} 次选到了及时压力评分更低的相位。压力得分是控制规则的排序依据，车辆随后等多久要用回放或闭环交通指标判断。']
    lines += ['','## 应如何解读','',
        '先看正常通信下各控制器是否表现合理，再看同控制器延迟后的配对变化。不能将probe与MP差异全归因于延迟，也不能以方法名称认定哪个更强。',
        'D0是及时计数/检测信息下同一策略的参考，不是最优控制上界；与其相位不同也不等于决策一定错误。',
        'MP真正使用邻居检测区排队，probe/ledger主要用累计离开计数。本轮没有把旧消息预测到当前，也没有实现完整候选方法。',
        'ledger只做道路总量的保守更新，不能自动恢复下游队列分布；同一消息的不同字段用途不能混为一谈。']
    if all(float(r['continuous_spillback_lane_seconds'])==0 for r in summaries):
        lines += ['','**在本轮原始需求和明确空间判据下，未观察到连续排队回溢。** 不能把入口附近偶发停驶或相位差异包装成严重回溢证据，也不能由此宣称延迟在所有交通状态下无害。']
    lines += ['','## 审计与局限','',
        '- `verification.json`复算边界车辆、消息、观测、相位时钟、红灯时钟、相位动作和空间回溢；不调用CityFlow。',
        '- FT_D0与FT_D30是阴性对照：不使用消息的策略不应因延迟队列本身改变交通轨迹；逐秒动作/物理记录核查见verification。',
        '- 连续排队按停驶阈值0.1m/s、前车距停止线≤10m、相邻车头间距≤12m、队尾距入口≤20m定义；阈值尚未实测标定。',
        '- 本地进口100m检测范围、出口20m警示、准确计数、空初态、35秒选灯和原生5秒相位0是边界；相位0允许右转，不是完整黄灯/全红。',
        '- 数据是作者加工的真实背景交通需求；通信延迟人为注入，仍然是仿真，不能直接声称现实部署收益。',
        '- 统计单位为运行/通信实现，不是逐秒样本。三个seed不足以给出确证性优越结论。',
        '- 30秒固定延迟是压力测试，不应当作普通专线常态。','',
        '## 证据入口','',
        '- [完整逐组汇总](summary.csv) · [配对差值](paired_differences.csv) · [独立复算](verification.json)',
        '- `cases/original_seed<seed>_<condition>/`：summary、车辆边界、消息、detector_audit、策略输入、决策、逐秒网络和终态。',
        '- 采样/发送/到达分开记录，乱序旧包不覆盖更新采样；当前远端真值只进入离线评价和参考评分。',
        '- 下一步应根据实测到的失效机制选择训练后的RL/历史补偿基线；不因影响小就暗中改需求或选择性删结果。']
    if manifest['smoke_only']:
        lines.insert(2,'**本文件只对应短程工程验收，不是完整一小时效果实验。**')
    (run/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(run/'descriptive_aggregates.json',aggregates)
    report_copy = ROOT/'reports'/('实验002-济南真实背景数据-'+run.name+'.md')
    text = (run/'report.md').read_text(encoding='utf-8')
    for name in ('summary.csv','paired_differences.csv','verification.json'):
        text = text.replace('('+name+')','(../results/experiment_002/'+run.name+'/'+name+')')
    report_copy.write_text(text,encoding='utf-8')
    if args.figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        output = ROOT/'figures'/run.name
        output.mkdir(parents=True,exist_ok=True)
        fig,axes = plt.subplots(2,2,figsize=(9,6.5),constrained_layout=True)
        metrics_to_plot = (
            ('mean_neighbor_queue_abs_error',1,'Downstream queue error','Mean absolute error (vehicles)'),
            ('mean_disagreement_rate',100,'Signal decisions changed','Decisions differing from timely input (%)'),
            ('delta_completed',1,'Trips completed in one hour','Change vs. 0 s (vehicles)'),
            ('delta_system_vehicle_seconds',1/3600,'Time spent in the system after warm-up','Change vs. 0 s (vehicle-hours)'))
        for ax,(key,scale,title,unit) in zip(axes.flat,metrics_to_plot):
            ax.axhline(0,color='0.65',linewidth=0.8)
            for prefix,label,marker in (('probe_D','Storage-based rule','o'),('MP_D','Max pressure','s')):
                series = sorted((a for a in aggregates if a['condition'].startswith(prefix)),
                                key=lambda a:int(a['condition'].split('_D')[1]))
                delays = [int(a['condition'].split('_D')[1]) for a in series]
                ax.plot(delays,[a[key]*scale for a in series],label=label,marker=marker,ms=4)
            ax.set(xlabel='Fixed message delay (s)',ylabel=unit,title=title)
            ax.set_xticks([0,5,10,20,30])
        axes[0,0].legend(frameon=False)
        fig.suptitle('Jinan signal control under delayed neighbor messages')
        fig.savefig(output/'jinan_delay_effects.png',dpi=180)
        fig.savefig(output/'jinan_delay_effects.svg')
        plt.close(fig)
    saved = run/'postprocessing_code'
    saved.mkdir(exist_ok=True)
    script_hashes = {}
    for name in ('analyze_realworld.py','verify_realworld.py','seal_run.py'):
        source = ROOT/'scripts'/name
        shutil.copy2(source,saved/name);script_hashes[name]=sha(source)
    save_json(run/'postprocessing_provenance.json',{'scripts':script_hashes,'python':sys.executable,'python_version':sys.version})
    print(json.dumps({'report':str(run/'report.md'),'cases':len(summaries),'conditions':len(aggregates)}))


if __name__=='__main__':
    main()
