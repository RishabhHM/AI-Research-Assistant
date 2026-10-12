FROM ghcr.io/astral-sh/uv:python3.13-bookworm AS base

WORKDIR /app

# Copy configuration files - Ignored; we will use --mount=type=bind instead below
# COPY pyproject.toml uv.lock ./

# UV_COMPILE_BYTECODE for generating .pyc files -> faster application startup.
# UV_LINK_MODE=copy to silence warnings about not being able to use hard links
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# Install dependencies
# Docker-managed build cache (not part of the final image but docker application); 
# speeds up future builds by reusing downloaded uv packages.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=/app/uv.lock \
    --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
    uv sync --frozen --no-default-groups

# Copy source code
# Current uv sync happens before COPY src, which is good. 
# Now, changing src/main.py doesn't force Docker to reinstall all your dependencies. 
COPY src /app/src
COPY alembic.ini /app/alembic.ini
COPY migrations /app/migrations

# Final runtime image: includes a minimal Linux (Debian) environment + Python needed to run the app.
# uv/build tools are left behind in the build stage.
FROM python:3.13-slim AS final

EXPOSE 8000

# PYTHONUNBUFFERED=1 to disable print() output buffering
ENV PYTHONUNBUFFERED=1
ARG VERSION=0.1.0
ENV APP_VERSION=$VERSION

WORKDIR /app

# Copy the virtual environment from the base stage
COPY --from=base /app /app

# Add virtual environment to PATH
ENV PATH="/app/.venv/bin:$PATH"

# Run the application
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"] 