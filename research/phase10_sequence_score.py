"""Scoring only. No interface to planners, geometry, motor commands or policy inputs."""
from phase10_reward import Ledger, potential, score


class SequenceAudit:
    """One authoritative terminal receipt for a fixed list of required observation tracks."""

    def __init__(self, targets, budget_steps):
        self.required = tuple(targets)
        if not isinstance(budget_steps, int) or budget_steps <= 0 or len(self.required) < 2:
            raise ValueError("require multi-object task and frozen budget")
        potential(self.required, (), (), None, 0)
        self.budget = budget_steps
        self.confirmed = {}
        self.ledger = Ledger()
        self.steps = 0

    def record(self, current, preserved, level, steps, *, result=None, end=False,
               home=False, episode_complete=False, residual_cost=0.):
        """Use the physical audit's confirmed results. No automatic retries after an incident.

        'steps' is absolute episode time. 'result' uses the local duration for that single
        task. 'preserved' is the latest independently reverified set, including a new item.
        """
        if self.ledger.ended or not isinstance(steps, int) or steps < self.steps:
            raise ValueError("invalid time or episode already scored")
        if not 0 <= level <= 8 or not isinstance(level, int):
            raise ValueError("invalid phase")
        preserved = set(preserved)
        kind = score(result) if result is not None else None
        if kind in ("success","strict") and (
            result.get("track")!=current or not 0 < int(result["steps"]) <= steps
        ):
            raise ValueError("missing or inconsistent audit evidence")
        self.steps = steps
        reason = None
        if kind=="hazard" or kind in ("success","strict") and current not in self.required:
            reason = "hazard"
        if kind in ("success","strict") and current in self.required:
            # Never accumulate multiple completions or upgrade a prior non-strict result.
            self.confirmed.setdefault(current,kind)
        retained = set(self.confirmed) & preserved
        if set(self.confirmed) != retained or steps > self.budget:
            reason = reason or "failure"
        if not reason and (end or steps == self.budget):
            if retained==set(self.required) and home and episode_complete:
                reason = "strict" if all(x=="strict" for x in self.confirmed.values()) else "success"
            else:
                reason = "failure"
        phi = potential(self.required,self.confirmed,preserved,current,level)
        entry = self.ledger.step(phi,reason,dict(time=steps/self.budget,residual=residual_cost))
        return dict(**entry,retained=len(retained),outcome=reason,phi=self.ledger.phi)


def audit_first_task():
    """Reconcile existing recorded stops, without authorizing a second movement or budget."""
    from phase10_archive import ROOT, read, save, OBS
    records = read(ROOT/"results/phase09-fleet-v1/test_trials.csv")
    out = []
    for row in records:
        if row["mode"] not in ("mixed","twin"):
            continue
        assert int(row["assigned"])==2
        assert not int(row["second_dispatch"] or 0) and not int(row["episode_complete"])
        ok = int(row["first_ok"])
        # 9o stores the first controller's result separately from the two-target task.
        audit = dict(row,stop="COMPLETE" if ok else "SAFE_STOP")
        kind = score(audit)
        assert (kind in ("success","strict"))==bool(ok)
        # No sensor receipt for the second object exists. No invented Track ID or budget.
        ledger = Ledger()
        first = ledger.step(20*ok/2)
        final = ledger.step(0,"hazard" if kind=="hazard" else "failure")
        out.append(dict(seed=row["seed"],mode=row["mode"],first_track=row["track"],
                        first_outcome=kind,first_complete=ok,reason=row["reason"],
                        bin_after=row["next_bin"],second_dispatch=0,episode_complete=0,
                        first_progress=first["progress"],end_progress=final["progress"],
                        terminal=final["terminal"],total=final["total"]))
    assert len(out)==len({r["seed"] for r in out})==20
    save(OBS/"sequence_audit.csv",out)


if __name__=="__main__":
    audit_first_task()
