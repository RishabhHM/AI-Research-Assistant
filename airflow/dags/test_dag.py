from datetime import datetime

from airflow.sdk import dag, task


@dag(
    dag_id="test_dag",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["stage1", "smoke-test"],
)
def hello_world():
    @task
    def say_hello():
        print("Hello from Airflow!")
        return "hello"

    @task
    def check_api_health() -> str:
        import httpx

        response = httpx.get("http://api:8000/api/v1/health", timeout=15)
        response.raise_for_status()
        body = response.json()
        if body["status"] != "ok":
            raise RuntimeError(f"API is degraded: {body['services']}")
        return "all services healthy"

    @task
    def check_database() -> str:
        from sqlalchemy import text
        from src.config import get_settings
        from src.db.database import Database

        database = Database(get_settings())
        database.startup()
        try:
            with database.get_session() as session:
                session.execute(text("SELECT 1"))
        finally:
            database.teardown()
        return "database reachable from Airflow"

    say_hello() >> [check_api_health(), check_database()]


hello_world()
