"""Causal 9n rate checks. The 9i file has a frozen source digest.

Only the rate window differs. Tests compare the physics loop with the locked
9i version and the two functions with the saved Kaggle implementation.
"""
import numpy as np

from phase09_pinch import h, paths, limits, rates, MAX_RATE


def stream_rates(previous, u, final):
    """Check the new finite differences, with the same end holds as rates()."""
    q = np.vstack([previous, u])
    if final:
        q = np.vstack([q, u[-1], u[-1]])
    return np.array(list(limits(q).values()))


def preview(p, state, u, target, closing, *, previous=None, final=True):
    """Check each physics substep against the table, arm and an observed cube proxy.

    No dynamic target state is imported. During closure only the two pads may touch the proxy.
    """
    if u is None:
        return "ik"
    if not np.all((p.lo<=u)&(u<=p.hi)):
        return "range"
    if previous is not None and (np.shape(previous)!=(3,6)
                                 or not np.array_equal(previous[-1],state.ctrl)):
        return "stale"
    peaks = rates(state.ctrl,u) if previous is None else stream_rates(previous,u,final)
    if (peaks>MAX_RATE).any():
        return "rate"
    mj,m,d,_,(qa,ua,*_)=p.empty
    paths.scenes.reset(mj,m,d,qa,ua,h.sample(0,"empty"))
    va=m.jnt_dofadr[m.actuator_trnid[ua,0]]
    d.qpos[qa],d.qvel[va],d.ctrl[ua]=state.q,state.velocity,state.ctrl
    d.qacc_warmstart[va]=state.warm
    mj.mj_forward(m,d)
    # Independent collision-only copy. Place a box reconstructed from the measurement.
    proxy=mj.MjData(m)
    proxy.qpos[:]=d.qpos
    g=m.geom("block_shape").id
    a=target.yaw*.5
    proxy.joint("block_free").qpos[:]=[*target.xy,target.top*.5,np.cos(a),0,0,np.sin(a)]
    # Keep the calibrated primitive and BVH unchanged. Check its enclosing volume against
    # observed extents before using this single-cube approximation.
    size=m.geom_size[g]*2
    if abs(target.width-size[0])>.004 or abs(target.top-size[2])>.004:
        return "proxy_size"
    robot=paths.old.robot_ids(m)
    if closing:
        # At closure, account for contact compliance. Use only a nominal isolated
        # model configured from camera geometry, never import scene state/IDs.
        proxy.qvel[va]=state.velocity
        proxy.ctrl[ua]=state.ctrl
        proxy.qacc_warmstart[va]=state.warm
        mj.mj_forward(m,proxy)
    for cmd in u:
        d.ctrl[ua]=cmd
        for _ in range(h.obj.SUBSTEPS):
            mj.mj_step(m,d)
            if d.ncon or d.warning.number.any():
                return "table_or_self"
            if closing:
                proxy.ctrl[ua]=cmd
                mj.mj_step(m,proxy)
                if proxy.warning.number.any():
                    return "proxy_warning"
            else:
                proxy.qpos[qa]=d.qpos[qa]
                mj.mj_fwdPosition(m,proxy)
            for i,j in proxy.contact.geom:
                if i not in robot and j not in robot:
                    continue
                if closing and ((i==g and j in p.pads) or (j==g and i in p.pads)):
                    continue
                return "proxy"
    return "clear"
