FROM python:3.12-slim
WORKDIR /srv
RUN pip install --no-cache-dir uv
# Install packages first: Docker reuses this layer until the lock file changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
COPY app ./app
EXPOSE 8000
CMD [".venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
