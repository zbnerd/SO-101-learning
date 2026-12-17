"""Serialization compatibility tests. No integration, research data, weights or ROS graph."""
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

REQUIRED = ("rosbags","rosbag2_py","rclpy","mujoco","PIL","numpy","tkinter")


@unittest.skipUnless(all(find_spec(p) for p in REQUIRED), "needs ROS 2 Jazzy, MuJoCo and rosbags")
class RosbagCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
        cls.addClassCleanup(sys.path.pop,0)

    def test_mcap_roundtrip_with_native_jazzy_reader(self):
        import numpy as np
        import mujoco as mj
        import rosbag2_py as rb
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
        from phase09_rosbag import Recorder, stamp
        from phase09_player import read_bag

        model = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><body><joint/><geom size=".01"/></body></worldbody></mujoco>')
        data = mj.MjData(model)
        mask = mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mj.mj_stateSize(model,mask))
        with TemporaryDirectory() as work:
            folder = Path(work)/"fixture"
            with Recorder(folder,["test"]) as bag:
                for i in range(4):
                    data.time = i/30
                    data.qpos[0] = i*.1
                    mj.mj_getState(model,data,state,mask)
                    bag.tick(i)
                    if i==0:
                        bag.text("run",{"fixture":True})
                    bag.joints("joint_states",data.qpos,data.qvel,data.qacc)
                    bag.pose("test",np.zeros(3),[1.,0.,0.,0.],np.arange(6.))
                    bag.vector("mujoco/integration",state)
                    bag.vector("gripper",[0.,i,i+1])
                    if i!=3:
                        bag.vector("limit_mask",np.zeros(12))
                        bag.camera("top",np.array([1,2,3],dtype=np.uint8))
            self.assertEqual(stamp(1440)-stamp(0),48_000_000_000)
            counts = bag.verify()
            reader = rb.SequentialReader()
            reader.open(rb.StorageOptions(uri=str(folder),storage_id="mcap"),rb.ConverterOptions("cdr","cdr"))
            types = {t.name:get_message(t.type) for t in reader.get_all_topics_and_types()}
            while reader.has_next():
                key,raw,t = reader.read_next()
                msg = deserialize_message(raw,types[key])
                counts[key] -= 1
                if hasattr(msg,"header"):
                    s = msg.header.stamp
                    self.assertEqual(t,s.sec*10**9+s.nanosec)
                if key.endswith("/pose"):
                    self.assertEqual(msg.pose.orientation.w,1.)
            self.assertFalse(any(counts.values()))
            meta,q,loads,clips = read_bag(folder,model)
            self.assertTrue(meta["fixture"])
            np.testing.assert_allclose(q[:,0],[0,.1,.2,.3])
            self.assertEqual(loads.shape,(4,3))
            self.assertEqual(clips.shape,(3,12))

    def test_missing_frame_rejected(self):
        from phase09_rosbag import Recorder
        with TemporaryDirectory() as work:
            with Recorder(Path(work)/"bad",["test"]) as bag:
                for frame in (0,2):
                    bag.tick(frame)
                    bag.text("contacts",[])
            with self.assertRaises(AssertionError):
                bag.verify()

    def test_playback_csv_no_skipped_or_duplicated_frames(self):
        import csv
        import numpy as np
        from phase09_player import PlaybackCSV

        with TemporaryDirectory() as work:
            root = Path(work)
            log = PlaybackCSV(root,sources=root/"sources")
            curve = np.zeros((1441,34))
            log.begin("bc",11,curve,0)
            log.through(0,1.)
            log.through(14,4.)
            log.through(14,4.)
            log.begin("bc",11,curve,14)
            log.through(1440,.25)
            log.close()
            file, = root.glob("playback_bc_original_seed_11_*.csv")
            with file.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["frame"]) for r in rows],list(range(1441)))
            self.assertEqual(rows[-1]["bag_time_ns"],"49000000000")
            self.assertEqual(rows[6]["speed"],"4.0")
            log.begin("bc",11,curve,888)
            log.through(890,1.)
            log.close()
            self.assertEqual(len(list(root.glob("playback_*.csv"))),2)

    def test_flat_playback_folder_keeps_source_and_variants_separate(self):
        import csv
        import numpy as np
        from phase09_player import PlaybackCSV

        with TemporaryDirectory() as work:
            root=Path(work)
            source=root/"input"/"bc"/"seed_11"
            source.mkdir(parents=True)
            sensor=source/"joints.csv"
            raw="model,seed,frame,sim_time_s,bag_time_ns,baseline_only\nbc,11,0,0,0,11\nbc,11,1,0,0,12\n"
            sensor.write_text(raw)
            out=root/"output"
            log=PlaybackCSV(out,sources=root/"input")
            curve=np.zeros((2,34))
            extra=(["pad_gap_mm"],np.array([[39.],[38.]]),np.ones((1,12)))
            for model,seed,condition in (("bc",11,"original"),("bc",11,"J"),("act",71,"h8")):
                log.begin(model,seed,curve,0,condition,None if condition=="original" else extra)
                log.through(1,1.)
                log.close()
                path,=out.glob(f"playback_{model}_{condition}_seed_{seed}_*.csv")
                with path.open() as f:
                    rows=list(csv.DictReader(f))
                self.assertEqual(len(rows),2)
                self.assertTrue(all(None not in row for row in rows))
                if condition=="original":
                    self.assertEqual(rows[1]["baseline_only"],"12")
                else:
                    self.assertNotIn("baseline_only",rows[0])
                    self.assertEqual(rows[1]["applied_rad_gripper"],"")
                    self.assertEqual(float(rows[1]["pad_gap_mm"]),38.)
            self.assertEqual(sensor.read_text(),raw)
            self.assertEqual(len(list(out.iterdir())),3)
