.PHONY: test quick research cpp
test:
	PYTHONPATH=src python -m unittest discover -s tests -v
quick:
	PYTHONPATH=src python -m svlab run --config configs/quick.json
research:
	PYTHONPATH=src python -m svlab run --config configs/research.json
cpp:
	$(MAKE) -C cpp

