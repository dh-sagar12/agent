# Makefile for the Resource-Constrained Agentic Planning Loop
#
# Common entry points:
#   make start        -> set up everything and launch the Streamlit web UI
#   make run          -> run all 5 tasks in the CLI
#   make test         -> run offline wiring tests (no API key needed)
#   make docker-start -> build + run the UI in Docker
#
# Run `make help` to see every target.

VENV    := .venv
PY      := $(VENV)/bin/python
PIP     := $(VENV)/bin/pip
STREAMLIT := $(VENV)/bin/streamlit
PORT    ?= 8501
IMAGE   := agent

.DEFAULT_GOAL := help

# --- environment ----------------------------------------------------------- #

$(VENV)/bin/activate: requirements.txt
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@touch $(VENV)/bin/activate

.PHONY: install
install: $(VENV)/bin/activate ## Create venv and install dependencies

.PHONY: env
env: ## Create .env from .env.example if missing
	@test -f .env || (cp .env.example .env && echo "Created .env -- add your OPENAI_API_KEY")

# --- run ------------------------------------------------------------------- #

.PHONY: start
start: install env ## Launch the Streamlit web UI (the application)
	@echo "Starting UI at http://localhost:$(PORT) (Ctrl+C to stop)"
	$(STREAMLIT) run UI/app.py --server.port $(PORT)

.PHONY: run
run: install env ## Run all 5 tasks in the CLI
	$(PY) main.py

.PHONY: task
task: install env ## Run a single task, e.g. `make task ID=4`
	$(PY) main.py --task $(ID)

.PHONY: cost-demo
cost-demo: install env ## Demo the cost enforcer firing first (task 3 @ $0.001)
	$(PY) main.py --task 3 --max-cost 0.001

.PHONY: test
test: install ## Run offline wiring tests (no API key required)
	$(PY) -m tests.test_graph_offline

# --- docker ---------------------------------------------------------------- #

.PHONY: docker-build
docker-build: ## Build the Docker image
	docker build -t $(IMAGE) .

.PHONY: docker-run
docker-run: docker-build env ## Run all 5 tasks in Docker
	docker run --rm --env-file .env $(IMAGE)

.PHONY: docker-start
docker-start: docker-build env ## Build + run the Streamlit UI in Docker
	docker run --rm --env-file .env -p $(PORT):$(PORT) $(IMAGE) \
		streamlit run UI/app.py --server.address 0.0.0.0 --server.port $(PORT)

# --- housekeeping ---------------------------------------------------------- #

.PHONY: clean
clean: ## Remove venv, caches, and the scratchpad workspace
	rm -rf $(VENV) workspace
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'
