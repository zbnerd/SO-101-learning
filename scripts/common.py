"""Shared CLI, settings and run receipts for the Kaggle harness."""

from datetime import datetime, timezone
from enum import Enum
from hashlib import file_digest
import json
from pathlib import Path
import re
import resource
import subprocess
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
RESULTS = ROOT / "results"
# JSON is a supported YAML 1.2 subset. Using it here keeps the local CLI stdlib-only.
BUDGET = json.loads((ROOT / "configs/resource_budget.yaml").read_text())
DEFAULTS = json.loads((ROOT / "configs/experiment_defaults.yaml").read_text())
RUN_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
SHA = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
SLUG = re.compile(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+")


class HarnessError(Exception):
    pass


class NotebookAccessError(HarnessError):
    """Kaggle reported that an exact notebook status could not be accessed."""


class WorkerStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETE = "COMPLETE"
    ERROR = "ERROR"
    CANCEL_REQUESTED = "CANCEL_REQUESTED"
    CANCEL_ACKNOWLEDGED = "CANCEL_ACKNOWLEDGED"
    NEW_SCRIPT = "NEW_SCRIPT"

    @property
    def active(self):
        return self in {self.QUEUED, self.RUNNING, self.CANCEL_REQUESTED}

    @property
    def terminal(self):
        return self in {self.COMPLETE, self.ERROR, self.CANCEL_ACKNOWLEDGED}


def emit(value):
    print(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        try:
            json.dump(data, tmp, indent=2, ensure_ascii=False, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def sha_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run_path(run_id):
    if not run_id or not RUN_ID.fullmatch(run_id):
        raise HarnessError("Invalid run ID.")
    return EXPERIMENTS / run_id


def receipt(run_id):
    path = run_path(run_id) / "receipt.json"
    if not path.is_file():
        raise HarnessError(f"No submission receipt for {run_id}.")
    return read_json(path)


def kaggle(*args, file_limit=None):
    def limit_output_files():
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))

    try:
        result = subprocess.run(["kaggle", *args], text=True, capture_output=True, check=False,
                                timeout=BUDGET["cli_timeout_seconds"],
                                preexec_fn=limit_output_files if file_limit is not None else None)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HarnessError(f"Kaggle {' '.join(args[:2])} unavailable ({type(exc).__name__}).") from exc
    if result.returncode:
        if args[:2] == ("kernels", "status"):
            message = '\n'.join((result.stdout, result.stderr))
            permission_error = f"Cannot access kernel '{args[2]}' (Permission 'kernels.get' was denied)."
            if permission_error in message:
                raise NotebookAccessError(f"Kaggle did not grant status access for {args[2]}.")
        # CLI stderr can include URLs and credentials. Retain the command and exit code only.
        raise HarnessError(f"Kaggle {' '.join(args[:2])} exited {result.returncode}.")
    return result.stdout


def check_cli():
    version = kaggle("--version").strip()
    if version != f"Kaggle CLI {DEFAULTS['kaggle_cli']}":
        raise HarnessError(f"Expected Kaggle CLI {DEFAULTS['kaggle_cli']}.")


def worker(target):
    output = kaggle("kernels", "status", target)
    match = re.search(r'^' + re.escape(target) + r' has status "KernelWorkerStatus\.([A-Z_]+)"$', output, re.M)
    if not match:
        raise HarnessError(f"Could not verify Kaggle status for {target}.")
    try:
        status = WorkerStatus(match.group(1))
    except ValueError as exc:
        raise HarnessError(f"Unknown Kaggle worker state for {target}.") from exc
    failure = re.search(r'^Failure message: "(.*)"$', output, re.M)
    return status, failure.group(1) if failure else None


def quota():
    try:
        rows = json.loads(kaggle("quota", "--format", "json"))
        data = {}
        for row in rows:
            key = row["resource"]
            if key not in {"GPU", "TPU"}:
                continue
            if key in data:
                raise ValueError("duplicate resource")
            refresh = datetime.fromisoformat(row["refreshAt"])
            if refresh.utcoffset() is None:
                raise ValueError("missing timezone")
            values = {}
            for field in ("used", "remaining", "total"):
                raw = row[field]
                if not re.fullmatch(r"[0-9]+\.[0-9]{2}h", raw):
                    raise ValueError("invalid duration")
                values[f"{field}_hours"] = float(raw[:-1])
            if values["remaining_hours"] > values["total_hours"]:
                raise ValueError("invalid quota")
            data[key] = {
                **values,
                "refresh_at": refresh.astimezone(timezone.utc).isoformat(),
                "refresh_local": refresh.astimezone(ZoneInfo(DEFAULTS["timezone"])).isoformat(),
            }
        if "GPU" not in data:
            raise ValueError("missing GPU")
        return {"observed_at": now(), **data}
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise HarnessError("Could not parse Kaggle quota JSON.") from exc


def run_cli(main):
    try:
        result = main()
        raise SystemExit(result or 0)
    except (HarnessError, OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Error: {exc}") from None
