.DEFAULT_GOAL := help
PYTHON        := python3
PIP           := pip
PKG           := promptdiff

.PHONY: help install install-dev lint fmt typecheck test test-unit test-integration \
        coverage clean build publish docs

help:                ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?##' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?##"}{printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

# ── Setup ─────────────────────────────────────────────────────────────────────
install:             ## Install runtime deps only
	$(PIP) install -e .

install-dev:         ## Install all deps including dev + extras
	$(PIP) install -e ".[all,dev]"
	pre-commit install

# ── Quality ───────────────────────────────────────────────────────────────────
lint:                ## Run ruff linter
	ruff check $(PKG) tests

fmt:                 ## Auto-format with ruff
	ruff format $(PKG) tests
	ruff check --fix $(PKG) tests

typecheck:           ## Run mypy strict type checking
	mypy $(PKG) --strict

# ── Tests ─────────────────────────────────────────────────────────────────────
test:                ## Run full test suite
	pytest tests/ -x

test-unit:           ## Run only unit tests
	pytest tests/unit/ -x

test-integration:    ## Run only integration tests (needs API keys)
	pytest tests/integration/ -x -m integration

coverage:            ## Generate HTML coverage report and open it
	pytest tests/ --cov=$(PKG) --cov-report=html
	open htmlcov/index.html 2>/dev/null || xdg-open htmlcov/index.html

# ── Build & Publish ───────────────────────────────────────────────────────────
clean:               ## Remove build artifacts
	rm -rf dist/ build/ *.egg-info .coverage htmlcov/ .mypy_cache/ .ruff_cache/ .pytest_cache/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true

build: clean         ## Build sdist + wheel
	$(PYTHON) -m hatchling build

publish: build       ## Publish to PyPI (requires PYPI_TOKEN env var)
	$(PYTHON) -m twine upload dist/* --username __token__ --password $$PYPI_TOKEN

publish-test: build  ## Publish to TestPyPI
	$(PYTHON) -m twine upload --repository testpypi dist/* --username __token__ --password $$TEST_PYPI_TOKEN

# ── Run ───────────────────────────────────────────────────────────────────────
run-example:         ## Run basic example suite
	promptdiff run examples/basic_suite.yaml --reporter terminal

run-example-html:    ## Run example suite and emit HTML report
	promptdiff run examples/basic_suite.yaml --reporter html --output report.html
	open report.html 2>/dev/null || xdg-open report.html
