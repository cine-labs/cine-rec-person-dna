.PHONY: install test test-integration lint bench demo sample build clean

# prefer the project venv when present (make runs without activation)
PY := $(shell test -x .venv/bin/python && echo .venv/bin/python || echo python3)

install:           ## editable install with the dev extra
	pip install -e ".[dev]"

test:              ## offline suite on a synthetic catalog (no DB, no TMDB key)
	$(PY) -m pytest -q

test-integration:  ## against a real cre DB (demo seed is enough): PERSON_DNA_TEST_DSN=...
	@test -n "$(PERSON_DNA_TEST_DSN)" || { echo "set PERSON_DNA_TEST_DSN to a cre database"; exit 1; }
	$(PY) -m pytest -m integration -q

lint:              ## ruff over the package, tests, benchmarks and examples
	$(PY) -m ruff check cine_rec_person_dna tests benchmarks examples

bench:             ## synthetic 20k-title build time + per-request feature cost
	$(PY) benchmarks/bench_build.py --titles 20000

demo:              ## profiles from cre's demo catalog into build/: CRE_DEMO=path/to/titles.jsonl.gz
	@test -n "$(CRE_DEMO)" || { echo "set CRE_DEMO to cine-rec-engine/demo/data/titles.jsonl.gz"; exit 1; }
	$(PY) -m cine_rec_person_dna build --jsonl $(CRE_DEMO) --out build/

sample:            ## regenerate examples/sample_demo.md (CI checks it byte-for-byte): CRE_DEMO=...
	@test -n "$(CRE_DEMO)" || { echo "set CRE_DEMO to cine-rec-engine/demo/data/titles.jsonl.gz"; exit 1; }
	$(PY) examples/make_sample.py $(CRE_DEMO)

build:             ## sdist + wheel
	$(PY) -m build

clean:             ## build/ is also where `make demo` writes, and dist/ where `make build` does
	rm -rf dist build *.egg-info .pytest_cache .ruff_cache
