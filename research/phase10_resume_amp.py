"""Retry one DDP batch without updating parameters, running statistics or cursors twice."""
import torch
from torch import distributed as dist


def consensus(flag):
    if dist.is_initialized():
        dist.all_reduce(flag,op=dist.ReduceOp.MAX)
    return int(flag.item())


def snapshot(model,device):
    # DDP forward mutates BatchNorm even when backward is discarded.
    state=[(v,v.detach().clone()) for v in model.buffers()]
    return state,torch.get_rng_state(),torch.cuda.get_rng_state(device) if device.type=="cuda" else None


@torch.no_grad()
def rollback(saved,device):
    buffers,cpu,cuda=saved
    for buf,before in buffers:
        buf.copy_(before)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda,device)


def guarded_step(net,batch,opt,scaler,weight,step,forward,report,*,groups=None):
    device=next(net.parameters()).device
    groups=(net,) if groups is None else tuple(groups)
    if not groups:
        raise ValueError("Missing gradient groups")
    before=snapshot(net,device)
    for amp in (True,False):
        opt.zero_grad(set_to_none=True)
        # The segmentation loss helper replaces batch["img"] with an upsampled float image.
        with torch.autocast(device.type,enabled=amp):
            loss,parts,_=forward(net,dict(batch) if isinstance(batch,dict) else batch)
        total=loss.float()*weight
        if amp:
            scaler.scale(total).backward()
            scaler.unscale_(opt)
        else:
            total.backward()
        # Complete the reducer on both ranks before deciding whether to retry.
        flag=(~torch.isfinite(torch.cat([total.detach().view(1),parts.detach().flatten()])).all()).int()
        try:
            for group in groups:
                torch.nn.utils.clip_grad_norm_(group.parameters(),10.,error_if_nonfinite=True)
        except RuntimeError as error:
            if "non-finite" not in str(error):
                raise
            flag.fill_(2)
        failure=consensus(flag)
        if not failure:
            if amp:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            return loss.detach(),parts.detach(),not amp
        opt.zero_grad(set_to_none=True)
        rollback(before,device)
        event=dict(step=step,precision="amp" if amp else "fp32",failure="norm" if failure==2 else "loss",
                   scale=scaler.get_scale())
        if not amp:
            report(dict(event,action="stop"))
            raise FloatingPointError(f"Step {step}: non-finite FP32 {event['failure']}. No update.")
        reduced=max(1.,min(64.,scaler.get_scale()*.5))
        scaler.update(new_scale=reduced)
        report(dict(event,action="retry_same_batch_fp32",next_scale=reduced))
        del total,loss,parts,_
