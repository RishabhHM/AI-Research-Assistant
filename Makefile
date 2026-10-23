.PHONY: help dev build start stop restart test logs status lint check-dags format clean migrate migration airflow-password reset

help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

dev: ## Run Uvicorn ASGI Server
	uv run uvicorn src.main:app --reload --port 8000

build: ## Build and start all services
	docker compose up --build -d

start: ## Start all services
	docker compose start

stop: ## Stop all services
	docker compose stop

restart: ## Restart/start all services
	docker compose restart

test: ## Run tests
	uv run pytest

logs: ## Follow service logs
	docker compose logs -f

status: ## Display status for running services
	docker compose ps

lint: ## Lint and type check
	uv run ruff check --fix
	uv run mypy src/ airflow/dags/

check-dags: ## Show DAG import errors as Airflow sees them (needs the airflow container running)
	docker compose exec -T airflow airflow dags list-import-errors

format: ## Format code
	uv run ruff format

clean: ## Clean up everything
	docker compose down -v
	docker system prune -f

migrate: ## Apply database migrations to the local database
	uv run alembic upgrade head

migration: ## Create a migration from model changes: make migration m="add pdf status"
	@test -n "$(m)" || (echo 'Usage: make migration m="describe the change"' && exit 1)
	uv run alembic revision --autogenerate -m "$(m)"

airflow-password: ## Print the Airflow admin password (it changes whenever the container is recreated)
	@echo "Waiting for Airflow to generate the password..."
	@until docker compose exec -T airflow test -f /opt/airflow/simple_auth_manager_passwords.json.generated 2>/dev/null; do sleep 5; done
	@docker compose exec -T airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated
	@echo ""

reset: ## ⚠️ Delete ALL data volumes and rebuild from scratch
	docker compose down -v
	docker compose up --build -d
	@echo "Waiting for Ollama..." && until docker compose exec -T ollama ollama list >/dev/null 2>&1; do sleep 2; done
	docker compose exec -T ollama ollama pull llama3.2:1b
	@echo "Waiting for the API..." && until curl -fs localhost:8000/api/v1/ping >/dev/null; do sleep 2; done
	uv run python -m scripts.seed_paper
	@$(MAKE) airflow-password
