.PHONY: install install-all test test-stdlib lint format typecheck demo report clean cpp cpp-test

install:
	python -m pip install -e .

install-all:
	python -m pip install -e ".[all,dev]"

test:
	python -m pytest --cov=qf_lab --cov-report=term-missing

test-stdlib:
	PYTHONPATH=src python -m unittest discover -s tests -v

lint:
	python -m ruff check src tests examples scripts

format:
	python -m ruff format src tests examples scripts
	python -m ruff check --fix src tests examples scripts

typecheck:
	python -m mypy src/qf_lab

demo:
	PYTHONPATH=src python -m qf_lab demo --config configs/demo.yaml

report:
	PYTHONPATH=src python scripts/run_research_pipeline.py --config configs/demo.yaml

cpp:
	cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
	cmake --build cpp/build --parallel

cpp-test: cpp
	ctest --test-dir cpp/build --output-on-failure

clean:
	rm -rf build dist *.egg-info .coverage htmlcov .mypy_cache .pytest_cache .ruff_cache
	rm -rf artifacts/* cpp/build
