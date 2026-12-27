"""Group the original fixtures into three runs. Each layout has exactly one physical trial per condition."""
from phase109_crossalloc import OUT,SPAN,prior
from phase109_crossaudit import singles

COHORTS = dict(sidefirst=['spana','spanb'],sidenext=['spanc','spancover'],sidelast=['spannew'])


def split():
    old = {r['seed']:r['job'] for r in prior.read(SPAN/'paired.csv')}
    data = singles()
    for job,groups in COHORTS.items():
        tasks = [x for x in data if old.get(x['id']) in groups]
        controls = tasks+([x for x in data if x['id'] not in old] if job=='sidenext' else [])
        yield job,dict(tasks=tasks,controls=controls)


if __name__=='__main__':
    for key,batch in split():
        print(key,len(batch['tasks']),len(batch['controls']))
        prior.save(OUT/(key+'.json'),batch)
