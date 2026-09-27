.PHONY: help dev build start stop restart test logs status lint format clean

help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

dev: ## Run Uvicorn ASGI Server
	uv run uvicorn src.main:app --reload --port 8000

build: ## Build and start all services
	docker compose up --build -d

start: ## Start all services
	docker compose start -d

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
	uv run mypy src/

format: ## Format code
	uv run ruff format

clean: ## Clean up everything
	docker compose down -v
	docker system prune -f