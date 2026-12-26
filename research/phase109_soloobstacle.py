"""Non-actuating evaluation only. Insert an opaque box into a frozen MuJoCo render."""
import numpy as np

# Offsets in the base XY axes, relative to the bin. No look at detector outcomes.
OFFSETS = [(0,0)]+[(x,y) for a in (20,40) for x in (-a,a) for y in (-a,a)]+[
    (-30,-30),(-72,0),(72,0),(0,-72),(0,72)]
SIZES = ((28,28),(12,12),(6,6),(3,5))


class BoxDepth:
    """Use the original render options. Neither the plant nor the collision model changes."""
    def __init__(self,t,r,origin):
        self.t,self.r,self.origin = t,r,origin
        self.empty = {}

    def select(self,x,y,width,height):
        self.depth = {}
        self.count = {}
        self.potential = {}
        self.error = 0.
        self.box = (np.array([width,width,height])*.0005,
                    self.origin+np.array([x,y,height/2])*.001) if width else None

    def enable_depth_rendering(self):
        self.r.enable_depth_rendering()

    def disable_depth_rendering(self):
        self.r.disable_depth_rendering()

    def update_scene(self,d,**kw):
        j = self.t.top
        self.key = tuple(np.r_[d.cam_xpos[j],d.cam_xmat[j]])
        self.data,self.opts = d,kw

    def render(self):
        if self.key in self.depth:
            return self.depth[self.key]
        r,key = self.r,self.key
        r.update_scene(self.data,**self.opts)
        if self.box is not None:
            sc,mj = r.scene,self.t.mj
            assert sc.ngeom<sc.maxgeom
            mj.mjv_initGeom(sc.geoms[sc.ngeom],mj.mjtGeom.mjGEOM_BOX,*self.box,
                            np.eye(3).ravel(),np.array([.9,.2,.12,1.],np.float32))
            # mjv_initGeom does not set segid. MuJoCo renders depth with
            # mjRND_SEGMENT, so uninitialized IDs can silently omit a box.
            sc.geoms[sc.ngeom].segid = sc.ngeom
            sc.ngeom+=1
        result = r.render().copy()
        if self.box is None:
            self.empty[key] = result
        else:
            # Diagnostic only. Counts never go to scan.measure or either decision.
            # Every mixed image must match an independent depth composition
            # at *all* pixels, including views with no visible returns.
            mj.mjv_initGeom(sc.geoms[0],mj.mjtGeom.mjGEOM_BOX,*self.box,
                            np.eye(3).ravel(),np.array([.9,.2,.12,1.],np.float32))
            sc.geoms[0].segid = 0
            sc.ngeom = 1
            alone = r.render().copy()
            self.potential[key] = int((alone<1.6).sum())
            err = float(np.abs(np.minimum(self.empty[key],alone)-result).max())
            assert err<1e-6, (err,self.box)
            self.error = max(self.error,err)
            changed = self.empty[key]-result>.00005
            self.count[key] = int(changed.sum())
        self.depth[key] = result
        return result


def test_case(t,reader,seed,prior,box):
    import phase09_sight as view
    import phase109_floor as bank
    import phase109_solo as solo
    reader.select(*box)
    first = view.crop(t,reader,seed,2,prior.center)
    a,b = bank.scan.measure(first,prior)
    record = dict(x_mm=box[0],y_mm=box[1],width=box[2],height=box[3],
                  first_mm=a.get('hole_mm'),first_raised=a.get('raised'),retry_mm=None,retry_raised=None,
                  stage='first',single=int(b is not None),eight=int(b is not None),
                  single_status='not_run',eight_status='not_run',extra_views=0,commands=0)
    if b is None:
        clouds = view.crop(t,reader,seed,12,prior.center)
        ref,b = bank.scan.measure(clouds,prior)
        record.update(stage='retry',retry_mm=ref.get('hole_mm'),retry_raised=ref.get('raised'),
                      single=int(b is not None),eight=int(b is not None))
        if b is None and bank.only_hole(a,prior) and bank.only_hole(ref,prior):
            # Both policies see the identical five calibrated clouds. The fixed
            # camera cannot read any output of the eight-view evaluator.
            one = solo.capture_one(t,reader,seed,12,prior.center)
            chosen,info = solo.decide(clouds,prior,ref,one)
            passed = bank.scan.measure(chosen,prior)[1] is not None
            extra = bank.capture(t,reader,seed,12,prior.center)
            if prior.center[1]>=0:
                assert np.array_equal(one,extra[0])
            name,chosen,checks,why = bank.choose(clouds,prior,ref,extra)
            full = bank.scan.measure(chosen,prior)[1] is not None
            assert int(passed)==info['used'] and full==(name is not None)
            record.update(stage='extra',single=int(passed),eight=int(full),single_status=info['status'],
                eight_status=why,solo_raised=info.get('raised'),solo_locked_raised=info['raised_locked'],
                solo_mm=info.get('hole_mm'),solo_fixed=info['locked_mm'],extra_views=len(reader.depth)-5,
                raised_all=checks[-1].get('raised'),raised_all_fixed=checks[-1]['raised_locked'],
                max_raised=max(x['raised_locked'] for x in checks[1:-1]),chosen=name)
    if reader.box is not None:
        counts = list(reader.count.values())
        assert len(counts)==5+record['extra_views']
        record.update(base_px=sum(counts[:5]),solo_px=counts[5] if len(counts)>5 else None,
                      visible=' '.join(map(str,counts)))
        potential = list(reader.potential.values())
        record.update(base_possible=sum(potential[:5]),solo_possible=potential[5] if len(counts)>5 else None,
                          possible=' '.join(map(str,potential)))
        if record['single'] and record['stage']!='extra':
            # Counterfactual veto only, after both actual decisions are frozen.
            clouds = first if record['stage']=='first' else clouds
            index = 2 if record['stage']=='first' else 12
            one = solo.capture_one(t,reader,seed,index,prior.center)
            extra = bank.capture(t,reader,seed,index,prior.center)
            if prior.center[1]>=0:
                assert np.array_equal(one,extra[0])
            record['post_one'] = bank.scan.measure(clouds+[one],prior)[0].get('raised')
            record['post_all'] = bank.scan.measure(clouds+extra,prior)[0].get('raised')
        record.update(checked_images=len(reader.potential),z_error_m=reader.error)
    else:
        # Cache empty reference images even for views not selected by the controller.
        solo.capture_one(t,reader,seed,12,prior.center)
        bank.capture(t,reader,seed,12,prior.center)
    return record


def probe(t,r,seed,prior,offsets=OFFSETS,targeted=()):
    from phase109_shell import certified
    assert certified(prior)
    q = t.d.qpos.copy()
    clock = t.d.time
    origin = t.d.body('round_bin').xpos.copy()+[0.,0.,.004]
    reader = BoxDepth(t,r,origin)
    rows = []
    regular = [(0,0,0,0)]+[(x,y,w,h) for w,h in SIZES for x,y in offsets]
    extra = [(x,y,w,h) for w,h in SIZES[1:] for x,y in targeted]
    for i,x in enumerate(regular+extra):
        assert np.linalg.norm(np.abs(x[:2])+x[2]/2)<101
        result = test_case(t,reader,seed,prior,x)
        rows.append(dict(seed=seed,subset='targeted' if i>=len(regular) else
                         'standard' if i else 'empty',**result))
    assert np.array_equal(q,t.d.qpos) and t.d.time==clock
    return rows
