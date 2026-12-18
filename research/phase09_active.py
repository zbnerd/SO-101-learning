"""9q-a/b/c, Kaggle CPU. Static paired rendering study, no actuation or online truth."""
from contextlib import contextmanager
import json
import platform
from time import sleep

import numpy as np
from phase09_active_layout import cases, VIEWS, Y_MM
from phase09_fsm import rig, parallel, h
from phase09_fsm_task import bins


@contextmanager
def hide_robot(t):
    """Visibility intervention on live and matched empty renderers for diagnosis only."""
    saved = []
    try:
        for table in (t, t.background):
            m = table.m
            robot = m.body_rootid[m.geom_bodyid] == m.body("base").id
            assert robot.sum() > 4 and robot[m.geom("left_pad").id]
            saved.append((table, m.geom_group.copy(), table.opts.geomgroup.copy()))
            table.opts.geomgroup[5] = 0
            m.geom_group[robot] = 5
        yield
    finally:
        for table, groups, options in saved:
            table.m.geom_group[:] = groups
            table.opts.geomgroup[:] = options


def fixture(t, kind, seed, layout, offset, yaw):
    t.configure(seed, False)
    t.m.cam_pos[t.top, 1] += offset
    assert t.lo[0] < yaw < t.hi[0]
    t.d.qpos[t.qa[0]] = t.d.ctrl[t.ua[0]] = yaw
    t.mj.mj_forward(t.m, t.d)
    parts = layout.props(bins.cam.scene.prop)
    if kind == "absent":
        parts = parts[:1]
    if kind == "occupied":
        # Second cube rests on the 4 mm floor at initialization.
        parts.append(bins.cam.scene.prop("second_block", layout.dest[:2], 2))
    t.place(parts)
    if kind == "occupied":
        t.d.joint("second_block_free").qpos[2] = .018
        t.mj.mj_forward(t.m, t.d)


def capture(t, renderer, seed):
    packet, (b, status) = bins.observe(t, renderer, seed, 0)
    first = status
    if first != "clear":
        _, (b, status) = bins.observe(t, renderer, seed, 1)
    # The detector has already returned. Depth pixels are used only to audit visibility.
    xyz, _, mask = bins.cloud(packet)
    rim = mask & (xyz[..., 2] > .043) & (xyz[..., 2] < .055)
    out = bins.fields(b, status)
    out.update(first=first, retries=int(first!="clear"), allowed=int(status=="clear"),
               rim_px=int(rim.sum()), foreground_px=int(mask.sum()))
    return out, rim, mask


def worker(index):
    sleep(.5*index)
    rows = []
    with rig() as (t, renderer, _, _):
        if index == 0:
            settings = dict(python=platform.python_version(), numpy=np.__version__,
                            mujoco=t.mj.__version__, threshold_mm=Y_MM, views=VIEWS,
                            resolution=[192,256], sigma_m=.00015, workers=3)
            (h.OUT/"protocol.json").write_text(json.dumps(settings, indent=2)+"\n")
        for kind, seed, layout in list(cases())[index::3]:
            for view, (offset, yaw, hidden) in VIEWS.items():
                fixture(t, kind, seed, layout, offset, yaw)
                if hidden:
                    with hide_robot(t):
                        out, rim, mask = capture(t, renderer, seed)
                else:
                    out, rim, mask = capture(t, renderer, seed)
                assert t.d.time == 0
                if view == "home":
                    home_rim = rim
                    home_mask = mask
                if view == "no_arm":
                    out.update(lost_rim_px=int((rim & ~home_rim).sum()),
                               lost_foreground_px=int((mask & ~home_mask).sum()))
                x, y, a = layout.dest
                expected = kind not in ("absent","occupied")
                err = (1000*np.linalg.norm([out["x"]-x,out["y"]-y,out["z"]-.024])
                       if kind!="absent" and out["detected"] else None)
                good = expected and out["allowed"] and out["name"]==layout.shape and err<=10
                rows.append(dict(split=kind, seed=seed, view=view, shape=layout.shape,
                                 cube_x=layout.cube[0], cube_y=layout.cube[1],
                                 dest_x=x, dest_y=y, dest_yaw=a, attempts=layout.attempts,
                                 inside=int(abs(y)*1000<=Y_MM), correct_clear=int(good),
                                 false_clear=int(out["allowed"] and not good), error_mm=err,
                                 **out))
    return (rows,)


if __name__ == "__main__":
    parallel(worker, ("views",))
