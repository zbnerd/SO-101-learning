"""Plan-only ranking. Fix all winners, including timed ablations, before physical evaluation."""
BUDGETS=(1,3,4,8,16,32)
TIME_MS=(1000,5000)


def pools(rows):
    methods=('direct','left','right','above','mean','rrt','rules','mse','directional','kmeans','diffusion')
    for mode in methods:
        allow=('direct','left','right','above') if mode=='rules' else (mode,)
        group=[r for r in rows if r['model'] in allow]
        if not group:
            continue
        full=sum(float(r['ms']) for r in group)+float(group[0]['gen_ms'])
        if mode=='mean':
            # A mean is only offered after both source routes have been checked.
            full+=sum(float(r['ms']) for r in rows if r['model'] in ('left','right'))
        yield mode,'full',group,full
        if mode in ('mse','directional','kmeans','diffusion','rules'):
            for k in BUDGETS:
                subset=group[:k]
                spent=sum(float(r['ms']) for r in subset)+float(group[0]['gen_ms'])
                yield mode,f'k{k}',subset,spent
            for ms in TIME_MS:
                elapsed=float(group[0]['gen_ms'])
                subset=[]
                for row in group:
                    elapsed+=float(row['ms'])
                    if elapsed>ms:
                        break
                    subset.append(row)
                yield mode,f'ms{ms}',subset,min(elapsed,float(ms))


def winner(rows):
    ok=[r for r in rows if int(r['valid'])]
    return min(ok,key=lambda r:(float(r['seconds']),float(r['length']),r['name']))['name'] if ok else ''


def required(rows):
    return {winner(group) for _,_,group,_ in pools(rows)}-{''}
