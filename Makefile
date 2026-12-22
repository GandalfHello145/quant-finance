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
	python scripts/excerpts.py --check

.PHONY: excerpts surface
excerpts:
	python scripts/excerpts.py
surface:
	PYTHONPATH=src python scripts/surface.py
