"""Scientific plots of the first predefined disagreement per traffic scenario."""
from pathlib import Path
import argparse
import csv
import gzip
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from delayed_tsc.core import Outgoing, Message, estimated_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = ROOT/'figures'/run.name
    output.mkdir(parents=True,exist_ok=True)
    details = []
    for scenario in ('low','original','pulse'):
        comparisons = list((run/'diagnostics').glob('*/'+scenario+'/comparison.json'))
        if not comparisons:
            continue
        chosen = next((p for p in comparisons if 'pulse_after_onset' in str(p)),comparisons[0])
        comparison = json.loads(chosen.read_text())
        case = run/'cases'/(scenario+'_seed11_cache_D30')
        events = json.loads((case/'event_examples.json').read_text())
        event = next((e for e in events if e['time_s']==comparison['time_s'] and e['intersection']==comparison['intersection']),None)
        if event is None:
            event = json.loads((chosen.parent/'selected_event.json').read_text())
        differences = {}
        for raw in event['input']['outgoing']:
            if raw['external_sink']:
                continue
            item = dict(raw)
            item['message'] = Message(**item['message']) if item['message'] else None
            estimate = estimated_count(Outgoing(**item),'cache')
            differences[item['road']] = abs(estimate-event['true_outgoing_counts'][item['road']])
        road = max(differences,key=differences.get)
        values = {}
        with gzip.open(case/'counters.csv.gz','rt',encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if row['road']==road:
                    values[int(row['time_s'])] = (int(row['vehicles']),int(row['entered_cumulative']),int(row['departed_cumulative']))
        decision = event['time_s']
        times = list(range(max(30,decision-60),min(max(values),decision+60)+1))
        fig,ax = plt.subplots(figsize=(8,3.7),constrained_layout=True)
        ax.plot(times,[values[t][0] for t in times],label='Actual road count (evaluation only)',linewidth=2)
        ax.plot(times,[values[t-30][1]-values[t-30][2] for t in times],label='Cached 30s-old count',linestyle='--')
        ax.plot(times,[values[t][1]-values[t-30][2] for t in times],label='Conservative local-entry ledger',linestyle=':')
        ax.axvline(decision,color='black',linewidth=0.8)
        ax.set(xlabel='Simulation time (s)',ylabel='Vehicles on directed road',
            title=f'{scenario}: {road}; decision t={decision}s, phase {event["action"]} vs timely reference {event["reference_action"]}')
        ax.legend(fontsize=8)
        fig.savefig(output/(scenario+'_first_disagreement.png'),dpi=180)
        fig.savefig(output/(scenario+'_first_disagreement.svg'))
        plt.close(fig)
        details.append({'scenario':scenario,'road':road,'selection':'largest count error outgoing link at first disagreement; not a causal attribution',
                        'comparison':comparison,'image':str(output/(scenario+'_first_disagreement.png'))})
    (output/'event_plot_notes.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'event_plots':len(details),'directory':str(output)}))


if __name__=='__main__':
    main()
