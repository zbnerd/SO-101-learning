"""Rendering and label generation only. No decision function consumes world state."""
import numpy as np
from scipy.spatial.transform import Rotation

import phase09_catalog as cat
import phase09_detection_scenes as scenes
import phase09_four as four
import phase09_hover as h
import phase09_instances as ins

PALETTE = np.array([[.89,.19,.11], [.1,.49,.91], [.15,.79,.41], [.9,.7,.07],
                    [.69,.21,.65], [.14,.13,.16], [.93,.93,.92]])
ALL = (*cat.OBJECTS, *cat.DESTS, *cat.VARIANTS, *cat.UNKNOWN,
       *("second_"+n for n in h.obj.ITEMS))


class Table:
    def __init__(self):
        self.mj, _, _, self.opts, _ = scenes.setup()
        self.m = m = cat.build(self.mj)
        self.qa, self.ua, self.lo, self.hi = h.sim.indices(self.mj, m)
        self.d = self.mj.MjData(m)
        self.geoms = {n: np.flatnonzero(m.geom_bodyid == m.body(n).id) for n in ALL}
        self.geoms["table"] = np.array([m.geom("table").id])
        self.size = m.geom_size.copy()
        self.local = m.geom_pos.copy()
        self.top = m.camera("top").id
        self.quat = m.cam_quat[self.top].copy()
        self.pos = m.cam_pos[self.top].copy()
        self.light = m.light_diffuse.copy()

    def clear(self, q):
        m, d = self.m, self.d
        self.mj.mj_resetData(m, d)
        for j, n in enumerate(ALL):
            if n in cat.DESTS:
                m.body(n).pos[:] = [-4, -j, 0]
            else:
                d.joint(n+"_free").qpos[:3] = [-4, -j, -5]
        d.qpos[self.qa] = d.ctrl[self.ua] = q

    def surface(self, name, color, material):
        key = name.removeprefix("second_")
        mid = self.m.material(material+"_"+key).id
        self.m.geom_matid[self.geoms[name]] = mid
        self.m.mat_rgba[mid] = [*color, 1.]
        self.m.geom_rgba[self.geoms[name]] = [.5, .5, .5, 1.]

    def configure(self, seed, randomized):
        m = self.m
        cam, arm, light, back, texture, shadow = [
            np.random.default_rng(s) for s in np.random.SeedSequence(seed+210).spawn(6)]
        q = h.HOME.copy()
        m.cam_pos[self.top] = self.pos
        m.cam_quat[self.top] = self.quat
        m.geom("shade").pos[:] = [-3, 0, 1]
        m.geom_size[:] = self.size
        m.geom_pos[:] = self.local
        if randomized:
            q[:4] += arm.uniform(-.09, .09, 4)
            m.cam_pos[self.top] += cam.uniform(-.018, .018, 3)
            rot = Rotation.from_quat(np.roll(self.quat, -1))*Rotation.from_rotvec(cam.uniform(-.04, .04, 3))
            m.cam_quat[self.top] = np.roll(rot.as_quat(), 1)
        self.shadows = bool(randomized and shadow.integers(2))
        m.light_castshadow[:] = self.shadows
        self.intensity = float(light.uniform(.58, 1.34)) if randomized else 1.
        m.light_diffuse[:] = self.light*self.intensity
        self.surface("table", back.uniform(.28,.82,3) if randomized else [.73,.68,.57],
                     texture.choice(["cloth", "gloss"]) if randomized else "gloss")
        self.clear(q)
        self.mj.mj_forward(m, self.d)
        return q

    def place(self, layout):
        for item in layout:
            name, xy, a = item["name"], item["xy"], item["angle"]
            factor = item["scale"]
            idx = self.geoms[name]
            self.m.geom_size[idx] = self.size[idx]*factor
            self.m.geom_pos[idx] = self.local[idx]*factor
            self.surface(name, PALETTE[item["color"]], item["material"])
            quat = [np.cos(a/2), 0, 0, np.sin(a/2)]
            if name in cat.DESTS:
                self.m.body(name).pos[:] = [*xy, 0]
                self.m.body(name).quat[:] = quat
            else:
                z = cat.SIZES[name.removeprefix("second_")][0]*factor/2000+.0005
                self.d.joint(name+"_free").qpos[:] = [*xy, z, *quat]
        self.mj.mj_forward(self.m, self.d)

    def capture(self, renderer, truth=False, camera="top"):
        return four.sense(self.mj, self.m, self.d, self.opts, renderer, camera, truth)

    def labels(self, ids, layout):
        out = []
        for item in layout:
            name = item["name"]
            mask = np.isin(ids, self.geoms[name])
            if not mask.any():
                continue
            x, y, r, b = ins.bbox(mask)
            out.append(dict(cls=cat.class_id(name), box=[x, y, r, b], xy=list(item["xy"]),
                            top=cat.SIZES[name.removeprefix("second_")][0]*item["scale"]*.001,
                            pixels=int(mask.sum()), crop=mask[y:b, x:r], **{k:item[k] for k in
                            ("name", "color", "angle", "material", "scale")}))
        return out


def prop(name, xy, color=1, angle=0., scale=1., material="gloss"):
    return dict(name=str(name), xy=np.array(xy), color=int(color), angle=float(angle),
                scale=float(scale), material=str(material))
