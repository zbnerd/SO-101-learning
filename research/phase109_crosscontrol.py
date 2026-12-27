"""Single-block controls with LOOK only. Use the same stop immediately before PLAN_GRASP."""
from unittest.mock import patch
from phase109_cross import Span,Lock,Cross,screen
from phase109_spanprobe import post,timed


def job(cases):
    post.torch.set_num_threads(1)
    rows = []
    with post.old.rig() as args:
        t = args[0]
        assert t.mj.__version__=='3.3.7'
        install = t.place

        # Adapt the existing two-block boundary probe at fixture construction only.
        def one(props):
            assert [x['name'] for x in props]==['block','round_bin','second_block']
            return install(props[:2])

        with patch.object(t,'place',one):
            for i,item in cases:
                for j in range(3):
                    policy,w = ((Span,30),(Lock,30),(Cross,0))[(i+j)%3]
                    with screen(t,w,True):
                        result = timed(args,dict(item,x=0.,y=0.),policy,j)
                    result.pop('second_mm',None)
                    rows.append(dict(result,width=w))
    return rows
