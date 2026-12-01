# One-command entry points. Override variables on the command line, e.g. `make train CONFIG=smoke ROOT=/tmp/fd`.
PY      ?= python
CONFIG  ?= full
ROOT    ?= outputs
DATA    ?= $(ROOT)/_scratch/$(CONFIG)
REPO    ?= neversi/freshdistill
TAG     ?= v1.0
MODEL   ?= mnv3_small
ARM     ?= kd-ens

.PHONY: help all install dev data train report checkpoints evaluate evaluate-sample verify smoke test test-all lint format clean

help:
	@echo "all              everything in order: dev, lint, test, data, train, report, checkpoints, verify"
	@echo "install          install the package and its dependencies"
	@echo "dev              install with test/lint/notebook tools"
	@echo "data             download and prepare both datasets (~2.5 GB download, once)"
	@echo "train            run the full, resumable experiment (GPU; ~10 A100-hours)"
	@echo "report           rebuild tables, figures and summaries from finished runs"
	@echo "checkpoints      download the released student checkpoints (REPO=$(REPO) TAG=$(TAG))"
	@echo "evaluate         evaluate checkpoints/\$$MODEL_\$$ARM_s0.pt on the split-0 test set"
	@echo "evaluate-sample  evaluate a checkpoint on the 32 bundled sample crops (no download)"
	@echo "verify           re-evaluate every checkpoint and compare with the recorded test F1"
	@echo "smoke            whole pipeline on synthetic data on CPU (~30 min)"
	@echo "test / test-all  unit tests / unit tests + smoke test"
	@echo "lint / format    ruff checks / ruff autoformat"

# Full reproduction, one step after another (stops at the first failure). Plain `make` only prints help.
all:
	$(MAKE) dev
	$(MAKE) lint
	$(MAKE) test
	$(MAKE) data
	$(MAKE) train
	$(MAKE) report
	$(MAKE) checkpoints
	$(MAKE) verify

install:
	$(PY) -m pip install -e .

dev:
	$(PY) -m pip install -r requirements-dev.txt -e .

data:
	$(PY) -m freshdistill prepare --config $(CONFIG) --root $(ROOT)

train:
	$(PY) -m freshdistill train --config $(CONFIG) --root $(ROOT)

report:
	$(PY) -m freshdistill report --config $(CONFIG) --root $(ROOT)

checkpoints:
	$(PY) scripts/download_checkpoints.py --repo $(REPO) --tag $(TAG)

evaluate:
	$(PY) -m freshdistill evaluate --model $(MODEL) --checkpoint checkpoints/$(MODEL)_$(ARM)_s0.pt \
		--data-root $(DATA) --split 0 --out $(ROOT)/predictions/$(MODEL)_$(ARM)_s0_test.csv

evaluate-sample:
	$(PY) -m freshdistill evaluate --model $(MODEL) --checkpoint checkpoints/$(MODEL)_$(ARM)_s0.pt \
		--data-root data/sample --split all --out $(ROOT)/predictions/$(MODEL)_$(ARM)_sample.csv

verify:
	$(PY) scripts/verify_checkpoints.py --data-root $(DATA)

smoke:
	$(PY) -m freshdistill train --config smoke --root $(ROOT)
	$(PY) -m freshdistill report --config smoke --root $(ROOT)

test:
	$(PY) -m pytest

test-all:
	$(PY) -m pytest -m "slow or not slow"

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

format:
	ruff format src tests scripts
	ruff check --fix src tests scripts

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
