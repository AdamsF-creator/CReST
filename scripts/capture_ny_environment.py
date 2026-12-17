"""Record the unchanged native environments used for experiment 008."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
import cityflow
import numpy

RUN = Path(__file__).resolve().parents[1] / "results/experiment_008/ny_receiving_v2"
if __name__ == "__main__":
    torch = json.loads(subprocess.check_output([
        "/home/seekr/venvs/traffic-torch/bin/python", "-c",
        "import json,torch,numpy,sys; print(json.dumps(dict(python=sys.version,executable=sys.executable,torch=torch.__version__,numpy=numpy.__version__)))"
    ], text=True))
    result = dict(simulation=dict(python=sys.version, executable=sys.executable, numpy=numpy.__version__,
        cityflow_module=cityflow.__file__, cityflow_module_sha256=hashlib.sha256(Path(cityflow.__file__).read_bytes()).hexdigest(),
        platform=platform.platform(), logical_cpus=os.cpu_count()), training=torch,
        concurrency=dict(simulation_workers=8, primary_verification_workers=3, assistant_verification_workers=5,
                         offline_analysis_workers=3),
        timing_note="Additional workers verify finished logs only. Aggregate wall times are not a controller-latency benchmark.")
    (RUN / "environment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)
