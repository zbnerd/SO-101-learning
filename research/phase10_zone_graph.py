"""Fixed-order, sensor-derived graph with explicit missing nodes, no teacher imports."""
import numpy as np

NAMES=('base','axis0','axis1','axis2','axis3','axis4','jaw','tcp',
       'target','rim','external','unobserved','table','top','minus','plus','option')
# xyz, local x axis, half extent, confidence, blocked fraction, active, joint position and rate, type
DIM=14+len(NAMES)


def vertex(xyz,axis=(1.,0.,0.),half=(0.,0.,0.),confidence=1.,occlusion=0.,q=0.,v=0.):
    return np.r_[xyz,axis,half,confidence,occlusion,1.,q,v]


def graph(links,robot,clouds,calibrations,unknown):
    """Foreground layers are hypotheses. Attaching a payload is outside empty-hand LOOK."""
    nodes=np.zeros((len(NAMES),DIM),np.float32)
    nodes[:,14:]=np.eye(len(nodes))
    nodes[0,:14]=vertex([0.,0.,0.])
    for j,(position,axis,half) in enumerate(links):
        nodes[j+1,:14]=vertex(position,axis,half,q=robot[j],v=robot[6+j])
    nodes[7,:14]=vertex(robot[18:21])
    cloud=np.vstack(clouds)
    z=cloud[:,2]
    target=(z>.024)&(z<.032)
    rim=(z>.043)&(z<.055)
    for i,test in enumerate((target,rim,(z>.055)),8):
        sample=cloud[test]
        if not len(sample):
            continue
        center=sample.mean(0)
        cov=(sample-center).T@(sample-center)
        axis=np.linalg.eigh(cov)[1][:,-1]
        axis*=1 if axis[abs(axis).argmax()]>=0 else -1
        nodes[i,:14]=vertex(center,axis,abs(sample-center).max(0),len(sample)/(len(sample)+60),unknown)
    nodes[11,:14]=vertex([.09,0,.032],half=[.336,.424,.032],confidence=1-unknown,occlusion=unknown)
    nodes[12,:14]=vertex([.12,0,-.023],half=[.43,.405,.023])
    for i,c in enumerate(calibrations,13):
        nodes[i,:14]=vertex(c[:3],-c[3:12].reshape(3,3)[:,2])
    assert np.isfinite(nodes).all()
    return nodes


def edges(nodes):
    xyz=nodes[:,:3]
    diff=xyz[None]-xyz[:,None]
    distance=np.linalg.norm(diff,axis=-1)
    lower=(abs(diff)-nodes[:,None,6:9]-nodes[None,:,6:9]).max(2)
    direction=nodes[:,3:6]@nodes[:,3:6].T
    chain=np.zeros_like(distance)
    for a,b in [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(5,7),(7,16)]:
        chain[a,b]=chain[b,a]=1
    active=nodes[:,11]*nodes[:,11,None]
    return np.dstack((diff,distance,lower,direction,chain,np.maximum.outer(nodes[:,10],nodes[:,10]),
                      np.minimum.outer(nodes[:,9],nodes[:,9]),(lower<=.008),active)).astype('f')


def links_from_robot(t):
    result=[]
    for j in t.m.actuator_trnid[t.ua,0]:
        body=t.m.jnt_bodyid[j]
        ids=np.flatnonzero(t.m.geom_bodyid==body)
        pos=t.d.xpos[body]
        rot=t.d.xmat[body].reshape(3,3)
        if len(ids):
            boxes=t.m.geom_aabb[ids]
            transform=t.d.geom_xmat[ids].reshape(-1,3,3)
            centers=t.d.geom_xpos[ids]+(transform@boxes[:,:3,None]).squeeze(2)
            half=np.max(abs(centers-pos)+(abs(transform)@boxes[:,3:,None]).squeeze(2),axis=0)
        else:
            half=np.zeros(3)
        result.append((pos.copy(),rot[:,0].copy(),half))
    return result


def candidate(empty,controls):
    """Empty-arm FK on an independent scratch state. No permission or world lookup."""
    from copy import copy
    mj,m,source,_,(qa,_,_,_)=empty
    d=copy(source)
    d.qpos[qa]=controls
    mj.mj_forward(m,d)
    pads=[m.geom(k).id for k in ('left_pad','right_pad')]
    return vertex(d.geom_xpos[pads].mean(0),d.body('gripper').xmat.reshape(3,3)[:,0])
