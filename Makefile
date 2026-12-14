PYTHON ?= python3
.PHONY: check reproduce test paper paper-replay
check:
	$(PYTHON) reproduce.py --check
reproduce:
	$(PYTHON) reproduce.py
test:
	$(PYTHON) -m unittest discover -s tests -v
paper:
	$(PYTHON) analysis/build_paper.py
paper-replay: reproduce
	$(PYTHON) analysis/build_paper.py --regenerated
