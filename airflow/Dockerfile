FROM apache/airflow:3.3.2-python3.13

COPY requirements.txt /requirements.txt

# Pinning apache-airflow stops pip from upgrading/downgrading Airflow while installing extras.
# The constraints file pins every dependency to the versions this Airflow release was tested with.
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" -r /requirements.txt \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-3.13.txt"
