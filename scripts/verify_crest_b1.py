"""Run the existing offline verifier with immutable model weights cached once."""
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
RUN=ROOT/"results/experiment_006/b1_jinan_v1"
os.environ["CREST_GRU_MODEL"]=str(RUN/"model")
from delayed_tsc import crest

weights,metadata=crest.load_gru_model()
for value in weights.values():
    value.flags.writeable=False


def cached_model():
    return weights,metadata


crest.load_gru_model=cached_model
import verify_realworld


def atomic_save(path,value):
    path=Path(path)
    temporary=path.with_name(path.name+f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    temporary.replace(path)


verify_realworld.save_json=atomic_save
sys.argv=[sys.argv[0],"--run",str(RUN/"evaluation")]
verify_realworld.main()
