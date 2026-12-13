CONFIG ?= baseline
CONCURRENCY ?= 4
ATTEMPTS ?= 2
COMPOSE = docker compose

.PHONY: up down clean bootstrap health seed test eval eval-dev eval-extra load switch release-check logs ps

up: ## собрать и запустить окружение (существующие данные сохраняются)
	$(COMPOSE) up -d --build
	@echo "Ждём готовность стека…"
	@sleep 5

down: ## остановить сервисы, сохранив данные (volumes остаются)
	$(COMPOSE) down

clean: ## УДАЛИТЬ данные только этого учебного проекта (volumes!) — см. README
	$(COMPOSE) down -v --remove-orphans
	rm -rf artifacts/*

bootstrap: ## venv для host-инструментов (health/seed/eval/load/switch)
	python3 -m venv tools/.venv
	tools/.venv/bin/pip install -q -r tools/requirements.txt

health: ## приложение + зависимости; LLM отдельно
	tools/.venv/bin/python tools/health.py

seed: ## загрузить выданные данные (идемпотентно, без удаления новых обращений)
	tools/.venv/bin/python tools/seed.py

test: ## автоматические проверки без платных вызовов (имитатор LLM)
	$(COMPOSE) exec -T app pytest -q /srv/tests

eval: ## make eval CONFIG=baseline ATTEMPTS=2 — оценка на cases_eval.jsonl
	tools/.venv/bin/python tools/eval_runner.py --config $(CONFIG) --split eval --attempts $(ATTEMPTS)

eval-dev:
	tools/.venv/bin/python tools/eval_runner.py --config $(CONFIG) --split dev --attempts $(ATTEMPTS)

eval-extra: ## 12 собственных сценариев
	tools/.venv/bin/python tools/eval_runner.py --config $(CONFIG) --split extra --attempts $(ATTEMPTS)

load: ## make load CONFIG=baseline CONCURRENCY=4 — 30 запросов после прогрева
	tools/.venv/bin/python tools/load_test.py --config $(CONFIG) --concurrency $(CONCURRENCY) --requests 30

switch: ## make switch CONFIG=candidate — переключение конфигурации без потери данных
	tools/.venv/bin/python tools/switch.py $(CONFIG)

release-check: ## функциональные тесты + компактный набор с настоящей моделью
	tools/.venv/bin/python tools/release_check.py --config $(CONFIG)

logs:
	$(COMPOSE) logs -f app

ps:
	$(COMPOSE) ps
