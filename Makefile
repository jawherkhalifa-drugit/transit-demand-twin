PY ?= python

install:
	$(PY) -m pip install -e ".[dev]"

run:
	$(PY) -m twin.run_all

quick:
	$(PY) -m twin.run_all --quick --no-animation --report-dir outputs/quick_report

test:
	$(PY) -m pytest -q

.PHONY: install run quick test
