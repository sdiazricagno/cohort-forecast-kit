FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg

COPY pyproject.toml README.md requirements.txt ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt

COPY configs ./configs
COPY scripts ./scripts

RUN useradd --create-home runner && mkdir -p /app/outputs && chown -R runner /app
USER runner

CMD ["python", "scripts/run_demo.py"]
