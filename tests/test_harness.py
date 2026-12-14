import base64
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha1, sha256
from io import BytesIO, StringIO
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import zipfile

import bundle
import collect
import common
import monitor
import preflight
import report
import retry
import submit
from config import episode_splits, validate
from evaluation.metrics import aggregate
sys.path.insert(0, str(common.ROOT / "datasets"))
from persistent import DATA_DIR, MANIFEST, mounted_dataset, publish
from training import checkpoint


def phase0():
    return common.read_json(common.ROOT / "configs/phase0-smoke.json")


def gpu_quota(used="0.11h", remaining="29.89h"):
    return [{"resource": "GPU", "used": used, "remaining": remaining, "total": "30.00h",
             "refreshAt": "2099-12-19T00:00:00+00:00"}]


class QuotaAndPreflightTests(TestCase):
    def test_real_cli_quota_shape_and_timezone(self):
        with patch("common.kaggle", return_value=json.dumps(gpu_quota())) as command:
            data = common.quota()
        command.assert_called_once_with("quota", "--format", "json")
        self.assertEqual(data["GPU"]["remaining_hours"], 29.89)
        self.assertEqual(data["GPU"]["refresh_local"], "2099-12-19T09:00:00+09:00")

    def test_missing_or_malformed_quota_fails_closed(self):
        for response in ("No quota information available", "[]", json.dumps(gpu_quota("NaNh"))):
            with self.subTest(response=response), patch("common.kaggle", return_value=response):
                with self.assertRaises(common.HarnessError):
                    common.quota()

    def test_cli_worker_enum_and_unknown(self):
        target = "geekdele/so101-robot-learning/3"
        for status in common.WorkerStatus:
            with patch("common.kaggle", return_value=f'{target} has status "KernelWorkerStatus.{status.value}"\n'):
                self.assertIs(common.worker(target)[0], status)
        with patch("common.kaggle", return_value=f'{target} has status "KernelWorkerStatus.PAUSED"\n'):
            with self.assertRaises(common.HarnessError):
                common.worker(target)

    def test_queue_interactive_confirmation_and_reserve(self):
        config = phase0()
        plan, _, _ = bundle.package(config)
        with TemporaryDirectory() as temp, patch("preflight.EXPERIMENTS", Path(temp)), \
             patch("preflight.check_cli"), patch("preflight.quota") as quota, patch("preflight.worker") as worker:
            quota.return_value = {"GPU": {"total_hours": 30, "remaining_hours": 3.2,
                                          "refresh_at": "2099-12-19T00:00:00+00:00"}}
            worker.return_value = common.WorkerStatus.QUEUED, None
            result = preflight.inspect(config, plan, False)
            self.assertFalse(result["ready"])
            self.assertEqual(len(result["blockers"]), 2)
            quota.return_value["GPU"]["remaining_hours"] = 29.89
            worker.return_value = common.WorkerStatus.COMPLETE, None
            self.assertTrue(preflight.inspect(config, plan, True)["ready"])

    def test_notebook_catalogue_distinguishes_missing_and_existing(self):
        target = "geekdele/so101-data-manager"
        anchor = common.DEFAULTS["gpu_kernel"]
        first = f'Next Page Token = after\n[{json.dumps({"ref": anchor})}]\n'
        with patch("preflight.kaggle", side_effect=[first, "Not found"]) as command:
            self.assertEqual(preflight.owned_notebook_state(target), "NOT_LISTED_FOR_OWNER")
            self.assertEqual(command.call_args.args[-2:], ("--page-token", "after"))
        with patch("preflight.kaggle", return_value=json.dumps([{"ref": target}, {"ref": anchor}])):
            self.assertEqual(preflight.owned_notebook_state(target), "EXISTS_STATUS_UNAVAILABLE")
        with patch("preflight.kaggle", return_value="Not found"):
            with self.assertRaises(common.HarnessError):
                preflight.owned_notebook_state(target)

    def test_phase0_gate_requires_offline_mount_gpu_and_optimizer_restore(self):
        digest = "a" * 64
        source = "geekdele/so101-robot-learning/4"
        checkpoint_hash = "b" * 64
        configs = {"kind": "act_train", "profile": "train_small", "dataset": {"manifest_sha256": digest}}
        fixtures = [
            ("dataset_mount", "dataset_sync",
             {"dataset_sha256": digest, "read_only_input": True, "internet_enabled": False}),
            ("phase0", "smoke", {"gpu_smoke": {"act_forward_backward": "pass"}}),
            ("act_train", "smoke", {"dataset_sha256": digest, "step": 100, "resumed_from_step": 0}),
            ("act_train", "smoke", {"dataset_sha256": digest, "step": 101,
                                   "resumed_checkpoint_manifest": checkpoint_hash,
                                   "resumed_checkpoint_kernel": source,
                                   "restored_optimizer": {"max_adamw_step": 100}}),
        ]
        with TemporaryDirectory() as temp, patch("preflight.RESULTS", Path(temp)):
            self.assertEqual(len(preflight.phase0_blockers(configs)), 3)
            for index, (kind, profile, metrics) in enumerate(fixtures):
                value = {"kind": kind, "profile": profile, "metrics": metrics,
                         "state": "COMPLETE", "success": True, "kernel": source}
                if index == 2:
                    value["checkpoint"] = {"storage": "notebook_output", "step": 100,
                                           "manifest_sha256": checkpoint_hash}
                common.write_json(Path(temp) / str(index) / "report.json", value)
            self.assertEqual(preflight.phase0_blockers(configs), [])

    def test_estimates_use_successful_comparable_runs(self):
        with TemporaryDirectory() as temp, patch("preflight.RESULTS", Path(temp)):
            for kind, run, runtime in (("phase0", "a", 100), ("phase0", "b", 200), ("act_train", "c", 400)):
                common.write_json(Path(temp) / run / "report.json", {
                    "kind": kind, "profile": "smoke", "accelerator": "NvidiaTeslaT4",
                    "success": True, "runtime_seconds": runtime,
                })
            self.assertEqual(preflight.estimates(phase0(), {"accelerator": "NvidiaTeslaT4"}), 150)


class SubmissionTests(TestCase):
    def test_bundled_code_is_single_deterministic_notebook(self):
        config = phase0()
        plan, meta, notebook = bundle.package(config)
        self.assertEqual(plan, bundle.package(config)[0])
        source = notebook["cells"][0]["source"]
        compile(source, "harness.ipynb", "exec")
        encoded = source.split("PAYLOAD = '", 1)[1].split("'", 1)[0]
        payload = base64.b64decode(encoded)
        self.assertEqual(sha256(payload).hexdigest(), plan["bundle_sha256"])
        with zipfile.ZipFile(BytesIO(payload)) as staged:
            self.assertTrue(all(member.date_time == (1980, 1, 1, 0, 0, 0) for member in staged.infolist()))
            self.assertEqual(json.loads(staged.read("config.json")), config)
            self.assertEqual(set(staged.namelist()), {"config.json", "budget.json", "simulation/smoke.py",
                                                       "training/gpu_smoke.py", "training/smoke_policy.py",
                                                       "configs/phase0-requirements.txt",
                                                       "configs/act-smoke-requirements.txt"})
        self.assertTrue(meta["enable_gpu"])
        self.assertEqual(meta["machine_shape"], "NvidiaTeslaT4")

    def test_dry_run_and_wrong_digest_never_push(self):
        with patch("submit.inspect", return_value={"ready": True}), patch("submit.kaggle") as kaggle:
            with redirect_stdout(StringIO()):
                submit.submit(phase0())
            with self.assertRaises(common.HarnessError):
                submit.submit(phase0(), "incorrect", True)
        kaggle.assert_not_called()

    def test_ambiguous_push_leaves_receipt_and_cannot_retry_same_id(self):
        config = phase0()
        plan, _, _ = bundle.package(config)
        with TemporaryDirectory() as temp, patch("submit.EXPERIMENTS", Path(temp)), \
             patch("common.EXPERIMENTS", Path(temp)), patch("submit.inspect", return_value={"ready": True,
                  "quota": None, "expected_seconds": 600}), \
             patch("submit.kaggle", return_value="Kernel push error") as kaggle, redirect_stdout(StringIO()):
            for _ in range(2):
                with self.assertRaises(common.HarnessError):
                    submit.submit(config, plan["approval_sha256"], True)
            self.assertEqual(common.receipt(config["run_id"])["push_state"], "pending")
        kaggle.assert_called_once()
        self.assertIn("--accelerator", kaggle.call_args.args)

    def test_cpu_notebook_never_requests_an_accelerator(self):
        dataset = {"name": "fixture", "repo_id": "owner/data", "revision": "a" * 40,
                   "license": "apache-2.0", "max_bytes": 1000}
        config = {"kind": "dataset_sync", "profile": "dataset_sync", "run_id": "data-fixture",
                  "timeout_seconds": 600, "dataset": dataset}
        storage = {"source": "geekdele/so101-data-manager", "title": "so101-data-manager"}
        plan, meta, _ = bundle.package(config, storage)
        self.assertFalse(meta["enable_gpu"])
        self.assertNotIn("machine_shape", meta)
        with TemporaryDirectory() as temp, patch("submit.EXPERIMENTS", Path(temp)), \
             patch("common.EXPERIMENTS", Path(temp)), patch("submit.inspect", return_value={"ready": True,
                  "quota": None, "expected_seconds": 600}), \
             patch("submit.kaggle", return_value="Kernel version 4 successfully pushed.") as kaggle, \
             redirect_stdout(StringIO()):
            submit.submit(config, plan["approval_sha256"], True, cpu_storage=storage)
            self.assertTrue(common.receipt(config["run_id"])["versioned_kernel"].endswith("/4"))
        self.assertNotIn("--accelerator", kaggle.call_args.args)

    def test_monitor_records_transitions_and_collects_terminal_run(self):
        states = [(common.WorkerStatus.QUEUED, None), (common.WorkerStatus.RUNNING, None),
                  (common.WorkerStatus.COMPLETE, None)]
        target = "geekdele/so101-robot-learning/3"
        with TemporaryDirectory() as temp, patch("common.EXPERIMENTS", Path(temp)), \
             patch("monitor.receipt", return_value={"versioned_kernel": target}), \
             patch("monitor.worker", side_effect=states) as worker, patch("monitor.sleep"), \
             patch("monitor.collect", return_value={"success": True, "paused": False}) as finalize, \
             redirect_stdout(StringIO()):
            self.assertEqual(monitor.monitor("test", 60, 5), 0)
            path = Path(temp) / "test/status-history.json"
            self.assertEqual([row["status"] for row in common.read_json(path)],
                             ["QUEUED", "RUNNING", "COMPLETE"])
        self.assertEqual(worker.call_count, 3)
        finalize.assert_called_once_with("test", common.WorkerStatus.COMPLETE, None)

    def test_standing_execution_pushes_after_preflight(self):
        config = phase0()
        with TemporaryDirectory() as temp, patch("submit.EXPERIMENTS", Path(temp)), \
             patch("common.EXPERIMENTS", Path(temp)), patch("submit.inspect", return_value={
                 "ready": True, "quota": None, "expected_seconds": 600,
             }), patch("submit.kaggle", return_value="Kernel version 5 successfully pushed.") as kaggle, \
             redirect_stdout(StringIO()):
            submit.submit(config, execute=True)
            self.assertEqual(common.receipt(config["run_id"])["approval_basis"], "standing_research_policy")
        kaggle.assert_called_once()

    def test_retry_requires_different_source_and_stops_on_repeated_failure(self):
        initial = phase0()
        plan, metadata, before = bundle.package(initial)
        config = {**initial, "run_id": "phase0-smoke-002"}
        _, _, after = bundle.package(config)
        with TemporaryDirectory() as temp, patch("retry.EXPERIMENTS", Path(temp) / "experiments"), \
             patch("retry.RESULTS", Path(temp) / "results"):
            def record(payload, notebook):
                run_id = payload["run_id"]
                path = retry.EXPERIMENTS / run_id
                common.write_json(path / "config.json", payload)
                common.write_json(path / "receipt.json",
                                  {"run_id": run_id, "target": plan["target"], "gpu": True,
                                   "submitted_at": run_id})
                common.write_json(path / "stage/harness.ipynb", notebook)
                common.write_json(retry.RESULTS / run_id / "report.json",
                                  {"state": "ERROR", "failure_signature": "python-import-conflict"})
            record(initial, before)
            with self.assertRaisesRegex(common.HarnessError, "workload failed"):
                retry.guard_failed_workload(config, plan["target"], retry.EXPERIMENTS, retry.RESULTS)
            repair = "Pin a compatible dependency."
            with self.assertRaisesRegex(common.HarnessError, "matches"):
                retry.authorize(config, plan, metadata, after, repair)
            after["cells"][0]["source"] = after["cells"][0]["source"].replace("import io", "import io  # repair")
            result = retry.authorize(config, plan, metadata, after, repair)
            self.assertEqual(result["approval_basis"], "standing_research_retry")
            record(config, after)
            third = {**initial, "run_id": "phase0-smoke-003"}
            with self.assertRaisesRegex(common.HarnessError, "same cause"):
                retry.authorize(third, plan, metadata, after, repair)

    def test_episode_split_and_timeout_validation(self):
        with self.assertRaises(common.HarnessError):
            episode_splits({"train": [1, 2], "validation": [2], "test": [3]})
        config = deepcopy(phase0())
        config["timeout_seconds"] = 601
        with self.assertRaises(common.HarnessError):
            validate(config)


class StorageTests(TestCase):
    def test_cpu_snapshot_and_mount_hash_validation(self):
        ds = {"repo_id": "owner/data", "revision": "a" * 40, "license": "apache-2.0", "max_bytes": 100000}
        files = {"meta/info.json": b'{"codebase_version":"v3.0","total_episodes":3}',
                 "data/chunk-000/file-000.parquet": b"fixture"}
        siblings = [SimpleNamespace(rfilename=name, size=len(content), lfs=None,
                                    blob_id=sha1(f"blob {len(content)}\0".encode() + content).hexdigest())
                    for name, content in files.items()]
        api = SimpleNamespace(dataset_info=lambda *args, **kwargs: SimpleNamespace(
            sha=ds["revision"], card_data={"license": ds["license"]}, siblings=siblings,
            private=False, gated=False,
        ))

        def fake_fetch(filename, local_dir, **kwargs):
            path = local_dir / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(files[filename])
            return path

        with TemporaryDirectory() as temp, patch("persistent.Path") as paths, redirect_stdout(StringIO()):
            root = Path(temp)
            mount = root / "input" / "data-manager"
            mount.mkdir(parents=True)
            budget = root / "budget.json"
            common.write_json(budget, common.BUDGET)
            paths.side_effect = lambda name: budget if name == "budget.json" else Path(name)
            publish({"dataset": ds}, mount, hf_api=api, fetch=fake_fetch)
            ds["manifest_sha256"] = common.sha_file(mount / MANIFEST)
            self.assertEqual(mounted_dataset(ds, mount.parent)[0], mount / DATA_DIR)
            (mount / DATA_DIR / "data/chunk-000/file-000.parquet").write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError, "integrity"):
                mounted_dataset(ds, mount.parent)

    def test_checkpoint_repository_verifies_uploaded_revision(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "weights").write_bytes(b"x")
            revision = "a" * 40

            def model_info(repo, **kwargs):
                rows = []
                for file in root.iterdir():
                    record = checkpoint.file_record(root, file)
                    rows.append(SimpleNamespace(rfilename=f"runs/test/00000001/{file.name}", size=record["size"],
                                                lfs=None, blob_id=record["git_blob"]))
                return SimpleNamespace(private=True, sha=revision, siblings=rows)

            api = SimpleNamespace(model_info=model_info, upload_folder=lambda **kwargs: SimpleNamespace(oid=revision))
            result = checkpoint.save(api, "owner/private", root, "test", 1, {"dataset": "frozen"})
            self.assertEqual(result["revision"], revision)
            self.assertEqual(result["manifest_sha256"], common.sha_file(root / checkpoint.MANIFEST))

    def test_kaggle_checkpoint_mount_checks_state_and_integrity(self):
        identity = {"policy": "act"}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            files = root / "checkpoint"
            required = {
                "pretrained_model/model.safetensors": b"weights", "pretrained_model/train_config.json": b"{}",
                "training_state/optimizer_state.safetensors": b"optimizer",
                "training_state/optimizer_param_groups.json": b"{}",
                "training_state/rng_state.safetensors": b"rng", "training_state/training_step.json": b'{"step": 100}',
            }
            for name, content in required.items():
                path = files / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            working = root / "input" / "notebook"
            working.mkdir(parents=True)
            pointer = checkpoint.save_output(files, working, 100, identity)
            self.assertEqual(checkpoint.restore_output(pointer, identity, working.parent),
                             working / "act-checkpoint/pretrained_model/train_config.json")
            (working / "act-checkpoint/training_state/optimizer_state.safetensors").write_bytes(b"broken")
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                checkpoint.restore_output(pointer, identity, working.parent)

    def test_collection_allowlist_and_declared_size(self):
        target = "owner/notebook/3"
        with TemporaryDirectory() as temp, patch("collect.listed_files", return_value={"metrics.json": 8}), \
             patch("collect.kaggle") as kaggle:
            path = Path(temp)
            (path / "metrics.json").write_text("{}")
            self.assertEqual(collect.download_small(target, {"metrics.json"}, path), {"metrics.json"})
            self.assertIn(r"\A(?:metrics\.json)\Z", kaggle.call_args.args)
            self.assertEqual(kaggle.call_args.kwargs["file_limit"], common.BUDGET["max_download_bytes"])
            (path / "metrics.json").unlink()
            with self.assertRaises(common.HarnessError):
                collect.download_small(target, {"metrics.json"}, path)

    def test_collection_persists_provenance_and_quota(self):
        record = {
            "run_id": "test", "kind": "phase0", "profile": "smoke", "gpu": True,
            "target": "owner/notebook", "versioned_kernel": "owner/notebook/2",
            "accelerator": "NvidiaTeslaT4", "bundle_sha256": "source",
            "quota_before": {"GPU": {"refresh_at": "window", "used_hours": 1}},
            "expected_seconds": 600,
        }
        quota_response = {"GPU": {"refresh_at": "window", "used_hours": 1.1}}

        def output(target, wants, path):
            self.assertEqual(target, "owner/notebook/2")
            objects = {"provenance.json": {"bundle_sha256": "source", "run_id": "test"},
                       "metrics.json": {"status": "pass"}, "runtime.json": {"runtime_seconds": 180}}
            for name, value in objects.items():
                self.assertIn(name, wants)
                common.write_json(path / name, value)
            return set(objects)

        with TemporaryDirectory() as temp, patch("collect.RESULTS", Path(temp)), \
             patch("collect.receipt", return_value=record), patch("collect.download_small", side_effect=output), \
             patch("collect.fetch_log", return_value="finished"), patch("collect.quota", return_value=quota_response), \
             redirect_stdout(StringIO()):
            result = collect.collect("test", common.WorkerStatus.COMPLETE)
            self.assertEqual(common.read_json(Path(temp) / "test/report.json"), result)
            self.assertTrue(result["success"])
            self.assertEqual(result["quota_measurement"]["account_gpu_delta_hours"], 0.1)

    def test_report_delta_and_unmeasured_evaluation(self):
        before = {"GPU": {"refresh_at": "same", "used_hours": 0.11}}
        after = {"GPU": {"refresh_at": "same", "used_hours": 0.21}}
        result = report.usage({"quota_before": before}, after, 180)
        self.assertEqual(result["account_hours_per_runtime_hour"], 2)
        after["GPU"]["refresh_at"] = "different"
        self.assertIsNone(report.usage({"quota_before": before}, after, 180))
        metrics = aggregate([{"scenario": "held_out", "episode": 1, "seed": 42, "task_success": True}])
        self.assertEqual(metrics["overall"]["task_success_rate"]["value"], 1)
        self.assertIsNone(metrics["overall"]["grasp_success_rate"]["value"])
