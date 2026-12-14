"""Gate a repaired retry under the standing research policy."""

import ast
import base64
from hashlib import sha256
from io import BytesIO
import zipfile

from bundle import canonical
from common import BUDGET, EXPERIMENTS, RESULTS, HarnessError, read_json


def implementation_sha(notebook):
    source = "".join(notebook["cells"][0]["source"])
    lines = source.splitlines()
    node = next(node for node in ast.parse(source).body if
                (isinstance(node, ast.Assign)
                 and len(node.targets) == 1 and getattr(node.targets[0], "id", "") == "PAYLOAD")
                or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and getattr(node.value.func, "id", "") == "bootstrap"))
    encoded = node.value.value if isinstance(node, ast.Assign) else node.value.args[0].value
    with zipfile.ZipFile(BytesIO(base64.b64decode(encoded))) as archive:
        files = {name: sha256(archive.read(name)).hexdigest() for name in archive.namelist()
                 if name not in {"config.json", "budget.json"}}
    return sha256(canonical({"bootstrap": "\n".join(lines[:node.lineno - 1]).rstrip(), "files": files})).hexdigest()


def workload(config):
    return {key: value for key, value in config.items() if key != "run_id"}


def guard_failed_workload(config, target, experiments, results):
    """Keep an unchanged failed workload from masquerading as a fresh run ID."""
    candidates = []
    for path in experiments.glob("*/receipt.json"):
        config_path = path.parent / "config.json"
        receipt = read_json(path)
        if receipt["target"] == target and config_path.is_file() and workload(read_json(config_path)) == workload(config):
            candidates.append(receipt)
    if not candidates:
        return
    latest = max(candidates, key=lambda s: s["submitted_at"])
    report = results / latest["run_id"] / "report.json"
    if not report.is_file():
        raise HarnessError("Collect the previous result for this workload before submitting another run.")
    if read_json(report)["state"] == "ERROR":
        raise HarnessError("This workload failed. Record the repair and use the next attempt instead of a fresh run ID.")


def authorize(config, plan, metadata, notebook, note):
    if plan.get("create_notebook") or metadata.get("enable_tpu") is not False:
        raise HarnessError("A retry requires an existing notebook and a supported CPU or GPU workload.")
    if len(note.strip()) < 8:
        raise HarnessError("Record the diagnosed cause and repair for this retry.")
    prefix, attempt = config["run_id"].rsplit("-", 1)
    history = sorted(EXPERIMENTS.glob(f"{prefix}-*/receipt.json"))
    if not history or len(history) > BUDGET["max_retries"] or int(attempt) != len(history) + 1:
        raise HarnessError("Retry needs the next consecutive attempt within the standing retry limit.")
    previous = read_json(history[-1])
    old_config = read_json(history[-1].parent / "config.json")
    if (previous["target"] != plan["target"] or previous["gpu"] != plan["gpu"]
            or workload(config) != workload(old_config)):
        raise HarnessError("A retry must use the same workload, target, accelerator and time limit.")
    signatures = set()
    for path in history:
        run = read_json(path)["run_id"]
        report_path = RESULTS / run / "report.json"
        if not report_path.is_file():
            raise HarnessError(f"Collect the exact terminal result for {run} before retrying.")
        report = read_json(report_path)
        signature = report.get("failure_signature")
        if report["state"] != "ERROR" or not signature:
            raise HarnessError(f"{run} needs a diagnosed ERROR before an automatic retry.")
        if signature in signatures:
            raise HarnessError(f"Retry stopped because the same cause recurred: {signature}.")
        signatures.add(signature)
    if implementation_sha(read_json(history[-1].parent / "stage/harness.ipynb")) == implementation_sha(notebook):
        raise HarnessError("The repaired payload matches the failed implementation.")
    return {"approval_basis": "standing_research_retry", "retry_of": previous["run_id"],
            "repair": note.strip(), "failure_signature": signature,
            "implementation_sha256": implementation_sha(notebook)}
