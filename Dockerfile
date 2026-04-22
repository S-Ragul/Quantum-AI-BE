FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for PyMuPDF and OCR
RUN apt-get update && apt-get install -y \
    libmupdf-dev \
    curl \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Install uv from official image (faster than pip install uv)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Create virtual environment using uv
RUN uv venv /app/venv

# Activate venv for all subsequent RUN, CMD, ENTRYPOINT instructions
ENV VIRTUAL_ENV=/app/venv
ENV PATH="/app/venv/bin:$PATH"

# Install Python dependencies using uv into the venv
COPY requirements.txt .
RUN uv pip install --no-cache -r requirements.txt

# Install Playwright Chromium for crawl4ai JS rendering
RUN playwright install chromium --with-deps

# Copy source code
COPY src/ ./src/
COPY config/ ./config/

# Create required directories and non-root user
RUN mkdir -p logs data && \
    useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.presentation.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
