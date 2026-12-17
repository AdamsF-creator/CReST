"""One independent CityFlow process per case to avoid engine state contamination."""
from pathlib import Path
import argparse
import json
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from delayed_tsc.simulation import simulate, save_json


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec',type=Path,required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    try:
        result = simulate(Path(spec['data']),spec['config'],Path(spec['output']),
                          spec['scenario'],spec['seed'],spec['condition'])
        print(json.dumps(result),flush=True)
    except Exception:
        error = traceback.format_exc()
        target = Path(spec['output'])
        target.mkdir(parents=True,exist_ok=True)
        save_json(target/'failure.json',{'status':'FAILED','traceback':error})
        print(error,file=sys.stderr,flush=True)
        raise SystemExit(1)
