"""Verify saved 9b video diffusion checkpoints and score masked Validation offsets on Kaggle CPU."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import phase09_diffusion_epochs as study
from phase09_diffusion_epochs import MODE, KIND, models, vf

RUN = "d1643a05fb81558b3e8b30e53ffdb70a144224d0a0f3487f7d2f3704ff54ead3"
EPOCHS = (14,29,30)
TOLERANCE = 1e-4


def load(path,d,epoch,record):
    assert vf.digest(path)==record["checkpoint_sha256"]
    ck = torch.load(path,map_location="cpu",weights_only=True)
    assert ck["epoch"]==epoch and ck["input_sha256"]==models.DATA[MODE]
    assert ck["seed"]==models.SEED and ck["check_sha256"]==study.full.CHECK
    assert ck["split_sha256"]==vf.SPLIT and (ck["mode"],ck["kind"],ck["config"])==(MODE,KIND,"rgb8")
    for key,value in d["stats"].items():
        torch.testing.assert_close(ck["stats"][key],value,rtol=0,atol=0)
    net = models.make(MODE,KIND)
    net.load_state_dict(ck["state_dict"],strict=True)
    opt = torch.optim.AdamW(net.parameters(),lr=ck["lr"],weight_decay=1e-4)
    opt.load_state_dict(ck["optimizer_state"])
    assert len(opt.state)==len(list(net.parameters()))
    for state in opt.state.values():
        assert state["step"].item()==182*epoch
        assert all(torch.isfinite(state[k]).all() for k in ("exp_avg","exp_avg_sq"))
    assert len(ck["cuda_rng"])==2 and all(x.dtype==torch.uint8 and x.numel()>0
        for x in [*ck["cuda_rng"],ck["order_rng"]])
    return net.eval()


@torch.no_grad()
def replay(net,d,record):
    stats = d["stats"]
    pred = []
    for idx in d["val"].split(64):
        x,rgb = models.inputs(d,idx,stats)
        # No future commands or labels are passed into the sampler.
        z = net.sample(x,rgb,d["noise"][idx],models.STEPS)
        pred.append((z*stats["diff_sd"]+stats["diff_mean"])*stats["action_sd"])
    pred = torch.cat(pred)
    assert pred.shape==(2982,8,6) and torch.isfinite(pred).all()
    idx = d["val"]
    # Independently gather each offset, without using a later episode's commands.
    ep = d["ep"]
    scores,counts = [],[]
    for j in range(8):
        valid = d["left"][idx]>=j
        i = idx[valid]
        assert np.array_equal(ep[i.numpy()],ep[(i+j).numpy()])
        assert np.array_equal(d["frame"][i.numpy()]+j,d["frame"][(i+j).numpy()])
        err = (pred[valid,j]-(d["a"][i+j]-d["q"][i]))/stats["action_sd"]
        counts.append(len(i))
        scores.append(float(err.double().square().mean().sqrt()))
    assert counts==d["report"]["counts"]["validation"]["valid_by_offset"]
    gap = abs(scores[0]-record["per_draw"][0]["rmse"])
    assert gap<TOLERANCE, gap
    return dict(counts=counts,rmse_by_offset=scores,first_gap=gap)


def main():
    start = perf_counter()
    torch.set_num_threads(2)
    study.verify_inputs()
    path, = models.INPUT.rglob("epochs.json")
    assert vf.digest(path)==RUN
    run = json.loads(path.read_text())
    assert run["source_sha256"]==vf.digest(Path(study.__file__))
    assert run["best_by_cap"]=={"14":14,"30":29} and run["draws"][0]==models.NOISE
    d = models.read(MODE,"cpu")
    records = {}
    for epoch in EPOCHS:
        ck_path = path.with_name(f"epoch_{epoch:02}.pt")
        record = run["scores"][str(epoch)]
        net = load(ck_path,d,epoch,record)
        result = replay(net,d,record)
        print(epoch,result,flush=True)
        records[str(epoch)] = dict(**result,checkpoint_sha256=vf.digest(ck_path),
                                   adamw_step=182*epoch,random_states_present=True)
    out = dict(source_sha256=vf.digest(Path(__file__)),run_sha256=RUN,split_sha256=vf.SPLIT,
               noise=models.NOISE,seed=models.SEED,tolerance=TOLERANCE,results=records,
               torch=str(torch.__version__),numpy=np.__version__,seconds=perf_counter()-start)
    Path("/kaggle/working/diffusion_replay.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
