.PHONY: install dev test lint serve example docker-build docker-up clean

install:
	pip install -e .

dev:
	pip install -e ".[anthropic,openai,dev]"

test:
	pytest -q

lint:
	ruff check src tests examples

serve:
	uvicorn agentic.api.server:app --host $${AGENTIC_HOST:-0.0.0.0} --port $${AGENTIC_PORT:-8000}

example:
	python examples/support_agent/run.py "Where is my order ORD-1001?"

example-mock:
	python examples/support_agent/run.py --mock "Where is my order ORD-1001?"

docker-build:
	docker build -f docker/Dockerfile -t agentic-ai-prod:latest .

docker-up:
	docker compose -f docker/docker-compose.yml up --build

clean:
	rm -rf .agentic .pytest_cache .ruff_cache dist build *.egg-info
