PYTHON ?= python3
CONFIG ?= configs/phase0-smoke.json
DATASET ?= so101-blue-cube
ATTEMPT ?= 1
LOCAL_OUT ?= results/local/phase0-smoke-001
EXECUTION = $(if $(REPAIR),--retry-fixed "$(REPAIR)",$(if $(APPROVE),--approve "$(APPROVE)",$(if $(filter 1,$(EXECUTE)),--execute,--dry-run)))
CONFIRM = $(if $(filter 1,$(CHECKED)),--interactive-clear)

.PHONY: quota status preflight smoke submit monitor collect resume report test \
        dataset-list dataset-sync dataset-verify dataset-status dataset-mount

quota:
	$(PYTHON) scripts/quota.py

status:
	$(PYTHON) scripts/status.py $(if $(RUN),--run "$(RUN)",$(if $(TARGET),--target "$(TARGET)"))

preflight:
	$(PYTHON) scripts/preflight.py "$(CONFIG)" $(CONFIRM)

smoke:
ifeq ($(LOCAL),1)
	$(PYTHON) -m venv .venv
	.venv/bin/python -m pip install -q -r configs/phase0-requirements.txt
	.venv/bin/python simulation/smoke.py configs/phase0-smoke.json "$(LOCAL_OUT)"
else
	$(PYTHON) scripts/submit.py configs/phase0-smoke.json $(EXECUTION) $(CONFIRM)
endif

submit:
	$(PYTHON) scripts/submit.py "$(CONFIG)" $(EXECUTION) $(CONFIRM)

monitor:
	$(PYTHON) scripts/monitor.py "$(RUN)"

collect:
	$(PYTHON) scripts/collect.py "$(RUN)" $(if $(filter 1,$(REFRESH_QUOTA)),--refresh-quota)

resume:
	$(PYTHON) scripts/resume.py "$(CONFIG)" $(if $(CHECKPOINT),--checkpoint "$(CHECKPOINT)",--from-run "$(FROM)") $(if $(filter 1,$(CREATE)),--create) $(EXECUTION) $(CONFIRM)

report:
	$(PYTHON) scripts/report.py $(if $(RUN),"$(RUN)")

dataset-list:
	$(PYTHON) scripts/dataset_registry.py

dataset-sync:
	$(PYTHON) scripts/dataset_sync.py "$(DATASET)" --attempt "$(ATTEMPT)" $(if $(filter 1,$(CREATE)),--create) $(EXECUTION) $(CONFIRM)

dataset-mount:
	$(PYTHON) scripts/dataset_mount.py "$(DATASET)" --attempt "$(ATTEMPT)" $(if $(filter 1,$(CREATE)),--create) $(EXECUTION) $(CONFIRM)

dataset-verify:
	$(PYTHON) scripts/dataset_verify.py "$(DATASET)" --version "$(VERSION)" $(if $(MANIFEST),--manifest "$(MANIFEST)")

dataset-status:
	$(PYTHON) scripts/dataset_registry.py "$(DATASET)" --remote

test:
	PYTHONPATH=scripts $(PYTHON) -m unittest discover -s tests -v
