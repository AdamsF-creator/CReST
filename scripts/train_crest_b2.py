"""Train a frozen current-cohort departure forecaster using separate demands."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from delayed_tsc.receiving import batch_gru
from delayed_tsc.realworld import sha,save_json
RUN=ROOT/"results/experiment_007/b2_jinan_v1"


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(23,16,batch_first=True)
        self.head=nn.Linear(16,1)

    def raw(self,x):
        rate=nn.functional.softplus(self.head(self.gru(x)[0][:,-1]).squeeze(-1))
        return rate*(x[:,-1,22]*35)

    def forward(self,x,available):
        return torch.minimum(self.raw(x),available)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(20261211)
    rng=np.random.RandomState(20261211)
    datasets={s:dict(np.load(RUN/(s+".npz"))) for s in ("train","validation")}
    tensors={s:{k:torch.tensor(v,dtype=torch.float32) for k,v in d.items()} for s,d in datasets.items()}
    train,val=tensors["train"],tensors["validation"]
    model=Predictor()
    optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    best=float("inf")
    best_state=None
    history=[]
    for epoch in range(40):
        model.train()
        order=rng.permutation(len(train["y"]))
        for first in range(0,len(order),512):
            idx=order[first:first+512]
            optimizer.zero_grad()
            loss=nn.functional.smooth_l1_loss(model(train["x"][idx],train["available"][idx]),train["y"][idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            error=torch.mean(torch.abs(model(val["x"],val["available"])-val["y"])).item()
        history.append(dict(epoch=epoch+1,validation_mae=error))
        if error<best:
            best=error
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch%5==0:
            print("epoch",epoch+1,"validation MAE",error,flush=True)
    model.load_state_dict(best_state)
    with torch.no_grad():
        raw=model.raw(val["x"]).numpy()
    errors={str(scale):float(np.mean(np.abs(np.minimum(scale*raw,datasets["validation"]["available"])-datasets["validation"]["y"])))
            for scale in (0,.5,1)}
    scale=float(min(errors,key=lambda k:(errors[k],float(k))))
    state=model.state_dict()
    weights=dict(ih=state["gru.weight_ih_l0"].numpy(),hh=state["gru.weight_hh_l0"].numpy(),
                 bi=state["gru.bias_ih_l0"].numpy(),bh=state["gru.bias_hh_l0"].numpy(),
                 out=state["head.weight"].numpy()[0],bias=state["head.bias"].numpy()[0])
    with torch.no_grad():
        expected=model.raw(val["x"][:1000]).numpy()
    x=datasets["validation"]["x"][:1000]
    difference=float(np.max(np.abs(batch_gru(x,weights)*(x[:,-1,22]*35)-expected)))
    assert difference<1e-4
    folder=RUN/"model"
    folder.mkdir(exist_ok=False)
    np.savez(folder/"weights.npz",**weights)
    save_json(folder/"model.json",dict(architecture="GRU(23,16),2 messages,softplus rate times horizon",
        compensation_scale=scale,validation_mae_by_scale=errors,numpy_torch_max_error=difference,
        training_samples=len(train["y"]),validation_samples=len(val["y"]),
        training_sha256=sha(RUN/"train.npz"),validation_sha256=sha(RUN/"validation.npz"),
        weights_sha256=sha(folder/"weights.npz"),training_seed=20261211,
        service_masks=json.loads((RUN/"learning_data.json").read_bytes())["service_masks"]))
    save_json(folder/"training_history.json",history)
    print("selected",scale,errors,flush=True)


if __name__=="__main__":
    main()
