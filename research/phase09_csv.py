"""CSV projections of the MuJoCo topics, aligned by integer ROS time."""
import csv
import json
from zipfile import ZIP_DEFLATED, ZipFile



def pose(p):
    q = p.orientation
    return [p.position.x,p.position.y,p.position.z,q.x,q.y,q.z,q.w]


def twist(m):
    return [c for v in (m.linear,m.angular) for c in (v.x,v.y,v.z)]


def fields(prefix,names):
    return [f"{prefix}_{n}" for n in names]


def export(ros,reader,folder,archive):
    # Only one episode in memory. A final observation has no outgoing action.
    channels = [c for c in reader.connections if "/camera/" not in c.topic
                and not c.topic.endswith(("/integration","/bin/pose"))]
    topics = {c.topic.removeprefix(ros.PREFIX):[] for c in channels}
    for c,ns,raw in reader.messages(connections=channels):
        stream = topics[c.topic.removeprefix(ros.PREFIX)]
        assert ns==ros.stamp(len(stream))
        stream.append(ros.TYPES.deserialize_cdr(raw,c.msgtype))
    meta = json.loads(topics["run"][0].data)
    n = len(topics["targets/applied"])
    assert len(topics["joint_states"])==n+1==1441
    axes,items = meta["axes"],meta["items"]
    coord = ["x_m","y_m","z_m","qx","qy","qz","qw"]
    keys = ["model","seed","frame","sim_time_s","bag_time_ns"]
    def base(t):
        return [meta["model"],meta["seed"],t,f"{t/30:.9f}",ros.stamp(t)]
    def values(t,k):
        msg = topics[k][t]
        return msg.position if hasattr(msg,"position") else msg.data
    def group(file,columns,total):
        labels = []
        for key,label in columns:
            width = len(values(0,key))
            if key=="limit_mask":
                labels += fields("native_clip",axes)+fields("sim_clip",axes)
            elif width==6:
                labels += fields(label,axes)
            else:
                assert width==48
                for lag in range(8):
                    labels += fields(f"{label}_k{lag}",axes)
        with (folder/file).open("w",newline="") as f:
            w = csv.writer(f)
            w.writerow(keys+labels)
            for t in range(total):
                row = [x for key,_ in columns for x in values(t,key)]
                assert len(row)==len(labels)
                w.writerow(base(t)+row)
    actions = []
    for key in meta["weights"]:
        actions += [(f"policy/{key}/raw",key+"_raw"),(f"policy/{key}/residual",key+"_residual_native")]
    actions += [("native/target","target_native"),("native/bounded","bounded_native"),
                ("targets/before_sim_limits","before_rad"),("targets/applied","applied_rad"),
                ("limit_mask","")]
    group("actions.csv",actions,n)
    with (folder/"joints.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(keys+[label for k in ("q_native","q_rad","dq_rad_s","ddq_rad_s2","torque_Nm","actuator_force")
                         for label in fields(k,axes)])
        for t,m in enumerate(topics["joint_states"]):
            assert m.name==axes
            w.writerow(base(t)+[*values(t,"native/state"),*m.position,*m.velocity,
                                *values(t,"joint_acceleration"),*m.effort,*values(t,"actuator_force")])
    with (folder/"gripper.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(keys+["jaw_rad","fixed_object_N","moving_object_N"]+fields("tcp",coord))
        for t,m in enumerate(topics["tcp/pose"]):
            w.writerow(base(t)+[*values(t,"gripper"),*pose(m.pose)])
    with (folder/"objects.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(keys+["object"]+coord+["vx_m_s","vy_m_s","vz_m_s","wx_rad_s","wy_rad_s","wz_rad_s","tcp_distance_m"])
        for t in range(n+1):
            for i,key in enumerate(items):
                p = topics[f"objects/{key}/pose"][t].pose
                v = topics[f"objects/{key}/twist"][t].twist
                w.writerow(base(t)+[key,*pose(p),*twist(v),values(t,"distance")[i]])
    with (folder/"contacts.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(keys+["contact","geom_a","geom_b","body_a","body_b",*coord[:3],
                         "fn_N","ft1_N","ft2_N","tn_Nm","tt1_Nm","tt2_Nm"]+
                   [f"{v}_{axis}" for v in ("normal","tangent1","tangent2") for axis in "xyz"])
        for t,msg in enumerate(topics["contacts"]):
            entry = json.loads(msg.data)
            assert entry["frame"]==t and entry["stamp_ns"]==ros.stamp(t)
            for j,c in enumerate(entry["contacts"]):
                w.writerow(base(t)+[j,*c["geom"],*c["body"],*c["xyz_m"],*c["wrench_local"],*c["basis_world"]])
    with (folder/"frames.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(keys+["camera_top","camera_wrist"])
        w.writerows(base(t)+[t,t] for t in range(n))
    with ZipFile(archive,"w",compression=ZIP_DEFLATED,compresslevel=4) as output:
        for file in sorted(folder.glob("*.csv")):
            output.write(file,arcname=file.name)
        output.writestr("run.json",json.dumps(meta,indent=2))
    return n
