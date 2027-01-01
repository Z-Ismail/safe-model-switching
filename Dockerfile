FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY switching switching
RUN pip install --no-cache-dir .
USER nobody
ENV LITELLM_LOCAL_MODEL_COST_MAP=True HOME=/tmp
CMD ["uvicorn", "--factory", "switching.gateway:create", "--host", "0.0.0.0", "--port", "8080"]
