"""Produce an evidence-bounded Chinese handoff after both pilot batches verify."""
from pathlib import Path
import argparse
import csv
import json
import statistics

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--fixed',type=Path,required=True)
parser.add_argument('--random',type=Path,required=True)
args = parser.parse_args()
fixed,random = args.fixed.resolve(),args.random.resolve()
total = 0
for run in (fixed,random):
    manifest = json.loads((run/'manifest.json').read_text())
    verification = json.loads((run/'verification.json').read_text())
    assert manifest['status']=='COMPLETED' and verification['status']=='VERIFIED'
    assert len(verification['cases'])==manifest['cases_planned']==manifest['cases_passed']
    total += manifest['cases_passed']
with (fixed/'summary.csv').open(encoding='utf-8') as f:
    fixed_rows = list(csv.DictReader(f))
with (random/'summary.csv').open(encoding='utf-8') as f:
    random_rows = list(csv.DictReader(f))
lines = ['# 首轮实验结论与下一步','', '## Material Passport','',
    '- 完成日期：2026-12-09（Asia/Singapore）。',
    f'- 个人论文独立目录：`E:/project/traffic/my_paper`。共{total}组一小时探索性仿真，另有4组短程成功验收。',
    '- 每组车辆、时间、输入及动作的独立复算全部通过。原始数据不改，源码/配置/环境和失败记录保留。',
    '- 这不是新算法的性能报告，也不是九种RL基线的延迟评测。','',
    '## 当前可以得出的判断','',
    '**可以确认：本设定下，旧消息会造成占用估计偏差，并改变一部分相位选择；闭环表现会随信息条件变化。还不能确认：现实通信滞后普遍造成严重回溢，或本文候选方案已优于已有方法。**',
    '效果不是单调的：更旧的信息未必在所有指标上更差，及时计数版本也不是最优控制。保守记账同样不保证改进。应先分析失效机制，再决定完整方法。','',
    '## 做了什么','',
    '- 以CoLLMLight完整16路口4×4路网为基础，不裁剪。进口100米排队、出口起始20米停驶警示为较及时本地信息；邻居累计离开量通过带采样/发送/接收时间的消息获得。',
    '- 源8000条需求有5条没有合法roadLink的掉头路线。原文件完整保留，所有条件均使用同一7995条合法基准；低需求与脉冲需求明确标作派生。',
    '- 72组固定延迟：3种需求×3个仿真seed×8条件；27组补充实验：3种需求×3个通信seed×及时/缓存/保守记账。',
    '- 固定延迟含0、1、5、10、30秒；随机逐消息0–10秒，并拒绝乱序旧消息。发送周期1秒、选灯间隔35秒。较长延迟是压力测试，不声称普通网络常态。',
    '- 规则控制器相同，只改变可用消息或占用重建方式；没有针对结果训练、调参。','',
    '## 固定延迟结果示例','',
    '以下列seed11的完整结果，避免将重复轨迹的均值包装成多次独立证据。低需求仅表示源需求约一半，不代表整个路网一定畅通。',
    '| 需求 | 信息条件 | 完成车辆 | 终点入口积压 | 平均路段停驶车辆 | 与同状态及时参考选灯不同率 |',
    '| --- | --- | ---: | ---: | ---: | ---: |']
for scenario in ('low','original','pulse'):
    for name in ('cache_D0','cache_D10','cache_D30','ledger_D30'):
        row = next(r for r in fixed_rows if r['scenario']==scenario and r['seed']=='11' and r['name']==name)
        lines.append(f'| {scenario} | {name} | {row["completed_vehicles"]} | {row["entry_buffer_at_end"]} | {float(row["mean_road_stopped_after_warmup"]):.2f} | {float(row["same_state_reference_action_disagreement_rate"]):.2%} |')
lines += ['','**不能只看排队下降。** 原始需求中，D10完成量由D0的2492降到2456，入口积压由4837增加到4853，但平均路段停驶数略降。这不是可据此宣布的改善：一部分车辆仍滞留在入口外。完整报告另给入口缓冲车秒、全系统存量车秒和长等待指标。','',
    '## 异步随机延迟','',
    '随机消息确实产生不同到达轨迹和乱序；实际缓存年龄比单包延迟范围更重要。下面按三个通信实现做描述，样本不足以报告显著性：','',
    '| 需求 | cache相对D0完成量变化（均值） | ledger相对cache完成量变化（均值） | cache决策时平均AoI |',
    '| --- | ---: | ---: | ---: |']
for scenario in ('low','original','pulse'):
    def mean(name,key):
        return statistics.mean(float(r[key]) for r in random_rows if r['scenario']==scenario and r['name']==name)
    delta = mean('cache_R0_10','completed_vehicles')-mean('cache_D0','completed_vehicles')
    ledger = mean('ledger_R0_10','completed_vehicles')-mean('cache_R0_10','completed_vehicles')
    age = mean('cache_R0_10','mean_message_age_at_decision_s')
    lines.append(f'| {scenario} | {delta:+.1f} | {ledger:+.1f} | {age:.2f}秒 |')
lines += ['','## 同状态分支：区分“相位改变”和“决策损失”','',
    '已重放3种需求的首个差异快照，并对脉冲需求增加1200秒之后的首个差异；变化前的pulse与original共享同一案例，不算独立证据。每个快照的原动作分支均逐秒复现原运行，再重复一次仍一致。只替换一个路口动作，其他路口和到达需求不变，比较后续35秒。',
    '这些指定的早期案例中，及时参考动作没有降低全网停驶车秒（相对原动作分别增加15、36、36、4车秒）；有的增加了本路口放行量，但全网表现未同步改善。**因此不能把“与及时参考不同”直接标成错误动作，更不能据此宣称已经发现严重回溢。**',
    '选例按首个差异和需求变化时刻确定，不按损失大小筛选；它们是案例，不是全局平均因果效应。','',
    '## 这一轮还不够的地方','',
    '1. 使用解释性规则探针，没有测试训练后的强控制器；某些条件入口积压很大，不能将其缺陷归因给所有强化学习方法。',
    '2. 道路总量/名义车位不是车道级瞬时接收能力，入口停驶和阻塞绿灯目前只是候选代理，需要用连续排队、真实放行和位置进一步核查。',
    '3. 固定需求、部分seed重复轨迹不构成多个有效需求样本；随机消息只有3个通信实现，暂无确证性显著性结论。',
    '4. 检测范围、无计数噪声、空初态、固定35秒选灯以及原生相位0（允许右转）是明确边界。未真实建模黄灯/全红、事故、丢包和完整现实感知链。',
    '5. 消息phase_elapsed本版指距上次有效绿灯开始的时间，本轮规则不使用它；后续服务预测前要区分原生相位持续时间。','',
    '## 下一步应做什么','',
    '优先把一个强交通基线接到同一观测/消息接口，确认其正常通信表现合理；在不泄露当前远端状态的前提下重新测试延迟。同步把阻塞代理升级为车道级、连续排队和实际放行核查。只有能明确指出哪些滞后造成可重复损失，才进入完整预测/风险控制模型训练。',
    '既有99组作为探索材料保留，不反复修改需求直到出现预定结论。','',
    '## 文件入口','',
    f'- [固定延迟完整报告](../results/experiment_001/{fixed.name}/report.md)',
    f'- [随机延迟完整报告](../results/experiment_001/{random.name}/report.md)',
    f'- [固定延迟复算证明](../results/experiment_001/{fixed.name}/verification.json)',
    f'- [随机延迟复算证明](../results/experiment_001/{random.name}/verification.json)',
    f'- [案例图与说明](../figures/{fixed.name}/event_plot_notes.json)',
    '- [实验协议](../docs/experiment_001_protocol.md)、[补充协议](../docs/experiment001b_random_delays.md)、[实施记录](../docs/development_log.md)。']
report = ROOT/'reports/首轮实验结论与下一步.md'
report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
metadata = ROOT/'metadata'
metadata.mkdir(exist_ok=True)
(metadata/'project_status.json').write_text(json.dumps({'status':'PILOT_COMPLETED_AND_VERIFIED','experiment_001_fixed':fixed.name,
    'experiment_001b_random':random.name,'simulation_cases_completed':total,'trained_proposed_model':False,
    'strong_rl_delay_comparison_completed':False,'report':'reports/首轮实验结论与下一步.md'},ensure_ascii=False,indent=2),encoding='utf-8')
print(report)
