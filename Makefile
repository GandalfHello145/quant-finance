.PHONY: test quick research cpp
test:
	PYTHONPATH=src python -m unittest discover -s tests -v
quick:
	PYTHONPATH=src python -m svlab run --config configs/quick.json
research:
	PYTHONPATH=src python -m svlab run --config configs/research.json
cpp:
	$(MAKE) -C cpp

.PHONY: frontier timing article math-check
frontier:
	PYTHONPATH=src python scripts/hedge_frontier.py
timing:
	PYTHONPATH=src python -m scripts.timing
	PYTHONPATH=src python -m scripts.phase
	PYTHONPATH=src python -m scripts.aggregation
article:
	cd paper && for doc in article supplement methods timing; do \
		for pass in 1 2 3; do \
			pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode "$$doc.tex" || exit 1; \
		done; \
		if grep -E 'Overfull|Missing character|LaTeX Warning:|pdfTeX warning' "$$doc.log"; then exit 1; fi; \
	done
math-check:
	python scripts/check_math.py
	python scripts/excerpts.py --check

.PHONY: excerpts surface
excerpts:
	python scripts/excerpts.py
surface:
	PYTHONPATH=src python scripts/surface.py
