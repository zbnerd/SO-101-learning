"""ROS 2 Jazzy MCAP output for MuJoCo telemetry. No ROS graph or robot driver."""
from collections import Counter
import json

import numpy as np
from rosbags.rosbag2 import Reader, StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

TYPES = get_typestore(Stores.ROS2_JAZZY)
T = TYPES.types
PREFIX = "/so101_sim/"
EMPTY = np.empty(0, dtype=np.float64)


def stamp(i):
    # Avoid the ROS uninitialized time value 0. Round each step independently.
    return 1_000_000_000 + (i*1_000_000_000+15)//30


def compact(x):
    return json.dumps(x, separators=(",",":"), allow_nan=False)


class Recorder:
    def __init__(self, path, names):
        self.path = path
        self.writer = Writer(path, version=9, storage_plugin=StoragePlugin.MCAP)
        self.connections = {}
        self.names = list(names)
        self.counts = Counter()

    def __enter__(self):
        self.writer.open()
        return self

    def __exit__(self, *args):
        self.writer.close()

    def tick(self, frame):
        self.ns = stamp(frame)
        self.time = T["builtin_interfaces/msg/Time"](*divmod(self.ns, 1_000_000_000))
        self.header = self.header_for("world")

    def header_for(self, name):
        return T["std_msgs/msg/Header"](self.time, name)

    def send(self, topic, msg):
        name = PREFIX+topic
        typ = msg.__msgtype__
        if name not in self.connections:
            self.connections[name] = self.writer.add_connection(name,typ,typestore=TYPES)
        conn = self.connections[name]
        assert conn.msgtype == typ
        self.writer.write(conn,self.ns,TYPES.serialize_cdr(msg,typ))
        self.counts[name] += 1

    def text(self, topic, value):
        self.send(topic,T["std_msgs/msg/String"](compact(value)))

    def vector(self, topic, value, label="joint"):
        v = np.ascontiguousarray(value,dtype=np.float64).ravel()
        assert np.isfinite(v).all()
        dim = T["std_msgs/msg/MultiArrayDimension"](label,len(v),len(v))
        layout = T["std_msgs/msg/MultiArrayLayout"]([dim],0)
        self.send(topic,T["std_msgs/msg/Float64MultiArray"](layout,v))

    def joints(self, topic, pos, velocity=EMPTY, torque=EMPTY):
        values = [np.ascontiguousarray(v,dtype=np.float64) for v in (pos,velocity,torque)]
        assert all(v.size in (0,len(self.names)) and np.isfinite(v).all() for v in values)
        self.send(topic,T["sensor_msgs/msg/JointState"](self.header,self.names,*values))

    def pose(self, name, xyz, quat, velocity=None):
        # MuJoCo wxyz -> ROS xyzw.
        w,x,y,z = quat
        pose = T["geometry_msgs/msg/Pose"](T["geometry_msgs/msg/Point"](*xyz),
                                           T["geometry_msgs/msg/Quaternion"](x,y,z,w))
        self.send(name+"/pose",T["geometry_msgs/msg/PoseStamped"](self.header,pose))
        if velocity is not None:
            vector = T["geometry_msgs/msg/Vector3"]
            twist = T["geometry_msgs/msg/Twist"](vector(*velocity[:3]),vector(*velocity[3:]))
            self.send(name+"/twist",T["geometry_msgs/msg/TwistStamped"](self.header,twist))

    def camera(self, name, png):
        msg = T["sensor_msgs/msg/CompressedImage"](self.header_for(name+"_optical"),
                                                   "rgb8; png compressed bgr8",png.ravel())
        self.send("camera/"+name+"/image_raw/compressed",msg)

    def verify(self):
        counts = Counter()
        with Reader(self.path) as reader:
            for c,ns,raw in reader.messages():
                assert ns==stamp(counts[c.topic]), (c.topic,ns,counts[c.topic])
                if counts[c.topic] in (0,self.counts[c.topic]-1):
                    msg = TYPES.deserialize_cdr(raw,c.msgtype)
                    if hasattr(msg,"header"):
                        st = msg.header.stamp
                        assert ns==st.sec*1_000_000_000+st.nanosec
                counts[c.topic] += 1
        assert counts==self.counts
        return dict(counts)
