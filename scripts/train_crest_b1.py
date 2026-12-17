"""Fit the departure predictor using training and validation demands only."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from delayed_tsc.crest import numpy_gru_predict

RUN=ROOT/"results/experiment_006/b1_jinan_v1"


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(22,16,batch_first=True)
        self.head=nn.Linear(16,1)

    def forward(self,x,available):
        state,_=self.gru(x)
        raw=nn.functional.softplus(self.head(state[:,-1]).squeeze(-1))
        return torch.minimum(raw,available)*(x[:,-1,17]>0)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(20261210)
    rng=np.random.RandomState(20261210)
    data={s:dict(np.load(RUN/(s+".npz"))) for s in ("train","validation")}
    tensors={s:{k:torch.tensor(v,dtype=torch.float32) for k,v in values.items()} for s,values in data.items()}
    model=Predictor()
    optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    history=[]
    best=float("inf")
    best_state=None
    train=tensors["train"]
    val=tensors["validation"]
    for epoch in range(40):
        model.train()
        order=rng.permutation(len(train["y"]))
        for first in range(0,len(order),512):
            idx=order[first:first+512]
            optimizer.zero_grad()
            prediction=model(train["x"][idx],train["available"][idx])
            loss=nn.functional.smooth_l1_loss(prediction,train["y"][idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction=model(val["x"],val["available"])
            error=torch.mean(torch.abs(prediction-val["y"])).item()
        history.append(dict(epoch=epoch+1,validation_mae=error))
        if error<best:
            best=error
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch%5==0:
            print("epoch",epoch+1,"validation MAE",error,flush=True)
    model.load_state_dict(best_state)
    with torch.no_grad():
        # Scale the raw prediction before applying the physical count bound.
        raw=nn.functional.softplus(model.head(model.gru(val["x"])[0][:,-1]).squeeze(-1)).numpy()
        raw*=data["validation"]["x"][:,-1,17]>0
    scale_errors={str(scale):float(np.mean(np.abs(np.minimum(scale*raw,data["validation"]["available"])-data["validation"]["y"])))
                  for scale in (0,.25,.5,.75,1)}
    scale=float(min(scale_errors,key=lambda k:(scale_errors[k],float(k))))
    state=model.state_dict()
    weights=dict(ih=state["gru.weight_ih_l0"].numpy(),hh=state["gru.weight_hh_l0"].numpy(),
                 bi=state["gru.bias_ih_l0"].numpy(),bh=state["gru.bias_hh_l0"].numpy(),
                 out=state["head.weight"].numpy()[0],bias=state["head.bias"].numpy()[0])
    sample=data["validation"]["x"][:1000]
    with torch.no_grad():
        expected=nn.functional.softplus(model.head(model.gru(torch.tensor(sample))[0][:,-1]).squeeze(-1)).numpy()
    actual=np.asarray([numpy_gru_predict(x,weights) for x in sample])
    difference=float(np.max(np.abs(actual-expected)))
    assert difference<1e-4,difference
    folder=RUN/"model"
    folder.mkdir(exist_ok=False)
    np.savez(folder/"weights.npz",**weights)
    metadata=dict(architecture="GRU(22,16),2 messages,softplus head",compensation_scale=scale,
        validation_mae_by_scale=scale_errors,selected_checkpoint_validation_mae=best,
        numpy_torch_max_error=difference,service_masks=json.loads((RUN/"learning_data.json").read_bytes())["service_masks"],
        training_data_sha256=hashlib.sha256((RUN/"train.npz").read_bytes()).hexdigest(),
        validation_data_sha256=hashlib.sha256((RUN/"validation.npz").read_bytes()).hexdigest(),
        weights_sha256=hashlib.sha256((folder/"weights.npz").read_bytes()).hexdigest(),
        training_seed=20261210,training_samples=len(data["train"]["y"]),validation_samples=len(data["validation"]["y"]),
        torch_version=torch.__version__)
    (folder/"model.json").write_text(json.dumps(metadata,indent=2))
    (folder/"training_history.json").write_text(json.dumps(history,indent=2))
    print(json.dumps({k:metadata[k] for k in ("compensation_scale","validation_mae_by_scale","numpy_torch_max_error")}),flush=True)


if __name__=="__main__":
    main()
