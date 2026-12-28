"""Place vetoes and completed rollouts on the same both-random denominator."""
from math import sqrt
from collections import Counter
from phase110_explore import OUT, ROOT, read, write


def counts(scope, arm, total, complete, strict):
    assert 0 <= strict <= complete <= total
    p = strict / total
    z = 1.96
    d = 1 + z**2/total
    delta = z*sqrt(p*(1-p)/total + (z/(2*total))**2)
    center = p + z*z/(2*total)
    return dict(group=scope, method=arm, n=total, complete=complete, strict=strict,
                rate=complete/total, strict_rate=p,
                low95=max(0., (center-delta)/d), high95=min(1., (center+delta)/d))


def compare():
    prior = read(ROOT/'results/phase09-range-v1/rates.csv')
    result = []
    for key in ('oA', 'oB', 'oC', 'oD'):
        rates = {r['metric']:int(r['k']) for r in prior
                 if r['group']==key and r['scope']=='all' and r['policy']=='fsm' and r['n']=='30'}
        result.append(counts('historical_'+key, 'fsm', 30, rates['complete'], rates['strict_complete']))
    fixtures = {r['seed']:r for r in read(OUT/'test_draws.csv') if r['accepted']=='1'}
    assert len(fixtures)==30 and Counter(r['shape'] for r in fixtures.values())=={'round_bin':15,'square_bin':15}
    paired = read(OUT/'paired.csv')
    direct = read(OUT/'direct.csv')
    for model in ('state','rgb'):
        test = [r for r in direct if r['model']==model]
        assert len(test)==30 and {r['seed'] for r in test}==fixtures.keys()
        assert all(fixtures[r['seed']]['initial']==r['initial'] and r['gate']=='look_rate'
                   and r['rate_ok']==r['issued']==r['recovered']=='0' for r in test)
        result.append(counts('both', 'direct_'+model, len(test), 0, 0))
    for row in read(OUT/'summary.csv'):
        if row['group']=='all':
            assert row['recovered']==row['strict_complete']
            result.append(counts('both',row['method'],int(row['n']),int(row['complete']),int(row['recovered'])))
    assert {r['seed']:r['initial'] for r in paired}=={k:v['initial'] for k,v in fixtures.items()}
    for name,full,strict in [('pair','either_complete','oracle_pair'),('three','any_complete','oracle_with_generated')]:
        result.append(counts('retrospective', name, len(paired),
                             sum(int(r[full]) for r in paired), sum(int(r[strict]) for r in paired)))
    write(OUT/'comparison.csv',result)
    print([(v['method'],v['complete'],v['strict']) for v in result])


if __name__=='__main__':
    compare()
