FROM python:3.13-slim

# Keep Python output unbuffered so the live agent trace streams to docker logs.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install dependencies first to leverage Docker layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application source.
COPY . .

# API keys are injected at runtime via --env-file, never baked into the image.
# Default command runs all 5 tasks; override args, e.g.:
#   docker run --rm --env-file .env agent python main.py --task 4
CMD ["python", "main.py"]
