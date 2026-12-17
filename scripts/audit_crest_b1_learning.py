"""Recompute validation metrics through the exported NumPy implementation."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from delayed_tsc.crest import numpy_gru_predict

RUN=ROOT/"results/experiment_006/b1_jinan_v1"
metadata=json.loads((RUN/"model/model.json").read_bytes())
for name in ("train","validation"):
    digest=hashlib.sha256((RUN/(name+".npz")).read_bytes()).hexdigest()
    key="training_data_sha256" if name=="train" else "validation_data_sha256"
    assert digest==metadata[key]
values=dict(np.load(RUN/"validation.npz"))
weights=dict(np.load(RUN/"model/weights.npz"))
age=np.rint(values["x"][:,-1,17]*35).astype(int)
added=values["x"][:,-1,16]*30
rate=values["x"][:,-1,19]*3
target=values["y"]
assert np.all(target>=0) and np.all(target<=values["available"])
assert np.all(target[age==0]==0)
raw=np.array([numpy_gru_predict(x,weights) for x in values["x"]])
prediction=np.minimum(metadata["compensation_scale"]*raw,values["available"])
prediction[age==0]=0
mae=float(np.mean(np.abs(prediction-target)))
assert abs(mae-metadata["validation_mae_by_scale"][str(int(metadata["compensation_scale"])) if metadata["compensation_scale"] in (0,1) else str(metadata["compensation_scale"])] )<1e-4
linear=np.minimum(values["available"],rate*age)
data=dict(status="VERIFIED",validation_samples=len(target),gru_export_mae=mae,
          ledger_mae=float(np.mean(target)),cache_mae=float(np.mean(np.abs(target-added))),
          linear_mae=float(np.mean(np.abs(linear-target))),by_age={})
for a in sorted(set(age)):
    mask=age==a
    data["by_age"][str(a)]=dict(count=int(mask.sum()),gru_mae=float(np.mean(np.abs(prediction[mask]-target[mask]))),
                               ledger_mae=float(np.mean(target[mask])),linear_mae=float(np.mean(np.abs(linear[mask]-target[mask]))))
(RUN/"learning_audit.json").write_text(json.dumps(data,indent=2))
print(json.dumps({k:v for k,v in data.items() if k!="by_age"}))
