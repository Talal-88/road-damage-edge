# The demo page with the models inside, so it also works offline.
FROM ghcr.io/astral-sh/uv:0.11.19-python3.12-trixie-slim

# OpenCV needs these two.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgl1 libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home app && mkdir /app && chown app /app
USER app
WORKDIR /app
ENV UV_NO_CACHE=1 UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never

# The packages change less often than the code, so they get their own layer.
COPY --chown=app pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project

COPY --chown=app src ./src
COPY --chown=app configs ./configs
COPY --chown=app examples ./examples
RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
# Loading the demo once downloads the models and shows that they work.
RUN python -c "from pathlib import Path; from road_damage_edge.config import load_config; from road_damage_edge.demo import Demo; Demo(load_config(Path('configs/default.yaml')))"

EXPOSE 7860
# Reachable from outside the container. "docker run" decides who can connect.
CMD ["rde", "demo", "--host", "0.0.0.0"]
