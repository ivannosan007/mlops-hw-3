CONFIG ?= baseline
CONCURRENCY ?= 4
COMPOSE = docker compose

.PHONY: up health seed test eval load down clean validate

validate:
	python3 tools/validate_data.py

up:
	$(COMPOSE) up -d --build

health:
	@curl -sf --max-time 5 http://127.0.0.1:8000/health && echo ""
	@curl -sf --max-time 5 http://127.0.0.1:8001/health && echo ""
	@curl -sf --max-time 5 http://127.0.0.1:8000/health/llm && echo ""

seed:
	$(COMPOSE) exec -T agent python3 -m src.agent.seed --config /app/configs/$(CONFIG).yaml --knowledge /app/data/knowledge.jsonl

test:
	pytest -q

eval:
	$(COMPOSE) exec -T agent python3 -m src.agent.cli eval --config /app/configs/$(CONFIG).yaml --split eval

load:
	$(COMPOSE) exec -T agent python3 -m src.agent.cli load --config /app/configs/$(CONFIG).yaml --concurrency $(CONCURRENCY) --requests-per-level 30

down:
	$(COMPOSE) down

clean:
	$(COMPOSE) down -v --remove-orphans
	rm -rf artifacts/*
