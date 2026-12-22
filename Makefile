.PHONY: test quick research cpp
test:
	PYTHONPATH=src python -m unittest discover -s tests -v
quick:
	PYTHONPATH=src python -m svlab run --config configs/quick.json
research:
	PYTHONPATH=src python -m svlab run --config configs/research.json
cpp:
	$(MAKE) -C cpp


.PHONY: frontier article math-check
frontier:
	PYTHONPATH=src python scripts/hedge_frontier.py
article:
	cd paper && for doc in article supplement; do \
		for pass in 1 2 3; do \
			pdflatex -halt-on-error -interaction=nonstopmode "$$doc.tex" || exit 1; \
		done; \
	done
math-check:
	python scripts/check_math.py

.PHONY: lab lab-grid
lab:
	python scripts/build_lab.py
	python scripts/lab_cover.py
	python scripts/fee_walkthrough.py
lab-grid:
	PYTHONPATH=src python scripts/build_lab.py --grid
	python scripts/lab_cover.py
	python scripts/fee_walkthrough.py
