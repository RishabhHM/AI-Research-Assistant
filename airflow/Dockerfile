FROM apache/airflow:3.3.2-python3.13

COPY requirements.txt /requirements.txt

# Pinning apache-airflow stops pip from upgrading/downgrading Airflow while installing extras.
# The constraints file pins every dependency to the versions this Airflow release was tested with.
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" -r /requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-3.13.txt"

# Download Docling's models into the image, so tasks never fetch them at runtime.
RUN docling-tools models download

# Create the PDF cache folder as the airflow user. A new named volume copies this folder's
# ownership; without it, Docker creates the mount point as root and writes fail.
RUN mkdir -p /opt/airflow/data/pdfs
