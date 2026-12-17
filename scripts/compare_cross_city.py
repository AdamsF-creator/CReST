"""Within-scenario effects and stratified 35-second replays on the frozen experiments."""
import csv
import gzip
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def rows(path):
    opening = gzip.open if path.suffix=='.gz' else open
    with opening(path,'rt',encoding='utf8',newline='') as stream:
        yield from csv.DictReader(stream)


def load(path):
    return json.loads(path.read_bytes())


def write_csv(path,records):
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def select_events(case,net,delay):
    exits={}
    for node in net['intersections']:
        if not node['virtual']:
            for phase in range(1,5):
                indices=node['trafficLight']['lightphases'][phase]['availableRoadLinks']
                exits[node['id'],phase]={node['roadLinks'][i]['endRoad'] for i in indices
                                          if node['roadLinks'][i]['type']!='turn_right'}
    current={}
    for row in rows(case/'counters.csv.gz'):
        t=int(row['time_s'])
        if 600<=t<=3565 and t%35==0:
            current[t,row['road']]=sum(json.loads(row['detector_queue']))
    groups=defaultdict(lambda:[0,0,None])
    for row in rows(case/'decisions.csv.gz'):
        t=int(row['time_s'])
        if not 600<=t<=3565:
            continue
        node=row['intersection']
        phase,ref=int(row['action']),int(row['reference_action'])
        dest=exits[node,phase]|exits[node,ref]
        delta={}
        for out in json.loads(row['input_json'])['outgoing']:
            m=out['message']
            if out['road'] in dest and m and not out['external_sink']:
                assert t-m['sampled_at']==delay
                delta[out['road']]=current[t,out['road']]-sum(m['detector_queues'])
        trend='external'
        if delta:
            road=min(delta,key=lambda r:(-abs(delta[r]),r))
            trend='growing' if delta[road]>=2 else 'clearing' if delta[road]<=-2 else 'stable'
        scores=sorted(json.loads(row['scores']).values(),reverse=True)
        margin='near' if scores[0]-scores[1]<=1 else 'wide'
        group=groups[trend,margin]
        group[0]+=1
        if phase!=ref:
            group[1]+=1
            if group[2] is None:
                group[2]=(t,node)
    return groups


def main(run,jinan):
    report=['# 跨城市邻居消息延迟实验','','同一需求场景内按控制器和种子配对。表中完成量取整小时统计，回溢和选灯分歧在热身后统计。P95 指观察窗口内累计停驶时间的第 95 百分位。纽约两档共用一个路网。','',
            '|场景|MP 延迟（秒）|换相位比例|平均每组完成量变化（辆）|P95 变化（秒）|平均连续回溢（车道秒）|',
            '|---|---:|---:|---:|---:|---:|']
    selected,comparisons,paired=[],[],[]
    for label,source in [('Jinan',jinan)]+[(s,run/s) for s in ('Hangzhou','NY_double','NY_triple')]:
        records=list(rows(source/'summary.csv'))
        assert len(records)==51 and load(source/'verification.json')['status']=='VERIFIED'
        bases={(r['controller'],r['seed']):r for r in records if r['name'] in ('MP_D0','FT_D0','probe_D0')}
        for row in records:
            b=bases[row['controller'],row['seed']]
            keys=['completed_vehicles','all_observed_vehicle_stopped_p95_s','max_demanded_red_s','continuous_spillback_lane_seconds',
                  'continuous_spillback_blocked_green_lane_seconds','mean_road_stopped_after_warmup']
            paired.append(dict(scenario=label,condition=row['name'],seed=row['seed'],
                               disagreement=float(row['same_state_reference_action_disagreement_rate']),
                               **{'delta_'+k:float(row[k])-float(b[k]) for k in keys}))
        for d in [0,1,5,10,30]:
            subset=[r for r in paired if r['scenario']==label and r['condition']==f'MP_D{d}']
            spill=mean(float(r['continuous_spillback_lane_seconds']) for r in records if r['name']==f'MP_D{d}')
            report.append(f"|{label}|{d}|{mean(r['disagreement'] for r in subset):.2%}|{mean(r['delta_completed_vehicles'] for r in subset):+.1f}|{mean(r['delta_all_observed_vehicle_stopped_p95_s'] for r in subset):+.1f}|{spill:.1f}|")
        spec=load(source/'specs/original_seed11_MP_D30.json')
        net=load(Path(spec['data'])/'roadnet.json')
        for delay in [5,10,30]:
            condition=f'MP_D{delay}'
            groups=select_events(source/'cases'/('original_seed11_'+condition),net,delay)
            for (trend,margin),(total,changes,event) in sorted(groups.items()):
                selected.append(dict(scenario=label,delay=delay,trend=trend,margin=margin,total=total,changes=changes,
                                     time=event[0] if event else '',intersection=event[1] if event else ''))
    write_csv(run/'paired_results.csv',paired)
    write_csv(run/'case_selection.csv',selected)
    failures=0
    for item in selected:
        if item['time']=='' or item['trend']=='external':
            continue
        label=item['scenario']
        source=jinan if label=='Jinan' else run/label
        dest=run/'diagnostics'/label/f"D{item['delay']}_{item['trend']}_{item['margin']}"
        if dest.exists() and not (dest/'summary.json').exists():
            from datetime import datetime
            dest.rename(dest.with_name(dest.name+'_incomplete_'+datetime.now().strftime('%Y%m%d%H%M%S%f')))
        if not (dest/'summary.json').exists():
            cmd=[sys.executable,'-B',str(run/'code/scripts/diagnose_realworld.py'),'--run',str(source),'--condition',
                 'MP_D'+str(item['delay']),'--event-time',str(item['time']),'--intersection',item['intersection'],'--destination',str(dest)]
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.with_suffix('.log').open('w') as log:
                code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
            if code:
                failures+=1
                continue
        result,=load(dest/'summary.json')
        assert result['status']=='VERIFIED_BRANCH'
        comparisons.append(dict(**item,**result['counterfactual_minus_factual']))
    if comparisons:
        write_csv(run/'replay_consequences.csv',comparisons)
    report+=['','## 同状态回放','',
             f'通过逐秒核验的路口案例共 {len(comparisons)} 个，未通过的回放有 {failures} 个。各层取首例，案例数量不能用于估计总体受损概率。','',
             '|场景|核验案例|及时消息减少排队|排队车秒相同|及时消息增加排队|','|---|---:|---:|---:|---:|']
    for label in ('Jinan','Hangzhou','NY_double','NY_triple'):
        effects=[r['target_detector_queued_vehicle_seconds'] for r in comparisons if r['scenario']==label]
        report.append(f'|{label}|{len(effects)}|{sum(x<0 for x in effects)}|{effects.count(0)}|{sum(x>0 for x in effects)}|')
    report+=['','[各条件配对结果](paired_results.csv) · [各层决策数量及取例](case_selection.csv) · [35 秒回放](replay_consequences.csv)']
    (run/'report.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    if failures:
        raise RuntimeError(f'{failures} snapshot replays require inspection')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
