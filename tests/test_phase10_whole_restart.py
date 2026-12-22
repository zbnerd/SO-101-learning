"""No model files, real examples or accelerator required."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase10_whole_restart import BACKUP,OUT,STAGE,audit,load,original,require_proof,resume,source


class Restart(unittest.TestCase):
    def test_source_and_bindings(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            signature=original(root/"base")
            proof=load(OUT/"whole-backup-check/backup.json")
            require_proof(proof,signature)
            for name,fn in (("whole-backup-check",audit),("whole-resume",resume)):
                fn(root/name)
                meta,cells=source(root/name)
                receipt=load(OUT/name/"run.json")
                self.assertEqual(meta["id"],receipt["id"])
                self.assertTrue(meta["is_private"] and not meta["enable_internet"])
                self.assertEqual(meta["enable_gpu"],name=="whole-resume")
                self.assertEqual(meta["dataset_sources"],[BACKUP])
                self.assertEqual(receipt["source"],hashlib.sha256(json.dumps(cells).encode()).hexdigest())
            self.assertEqual(source(root/"base")[1][1:-2],cells[1:-2])
            self.assertEqual(meta["machine_shape"],"NvidiaTeslaT4")
            self.assertEqual(meta["kernel_sources"],source(root/"base")[0]["kernel_sources"])
            self.assertTrue(receipt["no_run"])
            self.assertEqual(receipt["remaining_train_steps"],74160-proof["slots"][-1]["step"])

    def test_bad_receipt(self):
        proof=load(OUT/"whole-backup-check/backup.json")
        for field,value in (("sha256","changed"),("file","resume-1.pt"),("step",45200),
                            ("rank_samples",[0,0]),("rng_ranks",1),("optimizer_states",0)):
            sample=deepcopy(proof)
            sample["slots"][-1][field]=value
            with self.assertRaises(ValueError):
                require_proof(sample,proof["signature"])

    def test_recovery_cell(self):
        from phase10_full_label import identity
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            inp=root/"input"
            inp.mkdir()
            out=root/"working"/"rpl_whole_mix"
            slot="resume-0.pt"
            x=b"unit test"
            tag=hashlib.sha256(x).hexdigest()
            config={"unit":True}
            proof=dict(signature=identity(config),slots=[dict(file=slot,bytes=len(x),sha256=tag,step=45400)])
            cell=STAGE.replace("/kaggle/input",str(inp))
            def execute():
                exec(cell,dict(config=config,proof=proof,hashlib=hashlib,Path=Path,work=root))
            ck=dict(config=config,cursor=45400,step=45400,validation_step=0,rank_samples=[1452800]*2,world_size=2)
            with patch("phase10_whole_progress.run") as run, patch("phase10_whole_progress.OUT",out), \
                 patch("phase10_full_train.latest") as latest:
                with self.assertRaises(ValueError):
                    execute()
                (inp/slot).write_bytes(x)
                latest.return_value=None
                with self.assertRaises(ValueError):
                    execute()
                run.assert_not_called()
                latest.return_value=(ck,out/slot)
                execute()
                run.assert_called_once_with(root,config,hours=9.0)
                self.assertEqual((out/slot).read_bytes(),x)
                (out/slot).write_bytes(b"later")
                latest.return_value=(dict(ck,cursor=45600,step=45600),out/slot)
                execute()
                self.assertEqual((out/slot).read_bytes(),b"later")
                self.assertEqual((inp/slot).read_bytes(),x)


if __name__=="__main__":
    unittest.main()
