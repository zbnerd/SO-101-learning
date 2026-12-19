"""Telemetry only. No synthetic GPU work or forced CUDA synchronizations."""
import json
from pathlib import Path
import resource
from time import monotonic, process_time


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF)
    stat = Path("/proc/stat").read_text().splitlines()[0].split()
    ticks = list(map(int, stat[1:9]))
    return (monotonic(), process_time(), r.ru_nvcsw, r.ru_nivcsw, ticks[4], sum(ticks))


def delta(base):
    wall, busy, vol, preempt, io, total = (a-b for a,b in zip(cpu(), base))
    return dict(wall_s=wall, process_cpu_s=busy, voluntary=vol, involuntary=preempt,
                host_iowait_pct=100*io/total if total and io >= 0 else None)


class BlockMeter:
    """CUDA events measure transfers and reduction windows, which may overlap computation."""
    def __init__(self, device):
        self.device = device
        self.begin()

    def begin(self):
        self.base = cpu()
        self.transfers = []
        self.reductions = []
        self.pin_s = 0.

    def report(self, tmp, index):
        result = delta(self.base)
        result["pin_and_gather_s"] = self.pin_s
        result["input_worker"] = json.loads((tmp/f"{index}.supply").read_text())
        # These events precede the consumed collective results at the end of a block.
        for name, events in (("h2d", self.transfers), ("ddp_bucket", self.reductions)):
            values = [s.elapsed_time(t) for s,t in events if t.query()]
            result[name+"_ms"] = sum(values)
            result[name+"_events"] = len(values)
            result[name+"_pending"] = len(events)-len(values)
        return result


def measure_allreduce(state, bucket):
    """Use PyTorch's default mean all-reduce. The interval includes communication overlap."""
    import torch
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    future = allreduce_hook(None, bucket)

    def done(f):
        with torch.cuda.device(state.device):
            result = f.value()
            end.record()
            state.reductions.append((begin, end))
            return result

    return future.then(done)
