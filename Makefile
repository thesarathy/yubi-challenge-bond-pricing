IMAGE ?= yubi-bond-engine:1.0.0
OUT   ?= $(CURDIR)/out

.PHONY: run build test local local-test soak bench data clean

## One command: build the container, then price the sample data end to end
## (parity check vs exact engine, invariant checks, benchmarks, report).
run: build
	mkdir -p "$(OUT)"
	# Run as the caller's uid/gid so the report files written to the mounted
	# out/ folder are owned by (and writable for) the person who ran make.
	docker run --rm --user "$$(id -u):$$(id -g)" -v "$(OUT)":/app/out $(IMAGE) run

build:
	docker build -t $(IMAGE) .

## Full automated test suite inside the container.
test: build
	docker run --rm --entrypoint python $(IMAGE) -m pytest

## Without Docker (needs Python >= 3.11):  pip install --no-deps --require-hashes -r requirements.lock
local:
	PYTHONPATH=src python -m bondengine run

local-test:
	PYTHONPATH=src python -m pytest

## 2 000-example-per-property soak of the invariant tests.
soak:
	PYTHONPATH=src HYPOTHESIS_PROFILE=thorough python -m pytest tests/test_pricing.py tests/test_batch.py

bench:
	PYTHONPATH=src python -m bondengine bench --rows 100000

data:
	python scripts/make_sample_data.py

clean:
	rm -rf out .pytest_cache .hypothesis
