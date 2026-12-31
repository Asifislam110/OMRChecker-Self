FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 libstdc++6 && rm -rf /var/lib/apt/lists/*
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.lock && pip check
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TMPDIR=/work HOME=/work OPENCV_IO_MAX_IMAGE_PIXELS=60000000 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN install -d -m 0700 -o 10001 -g 10001 /work
WORKDIR /app
COPY docker/__init__.py ./src/__init__.py
COPY src/reliable_omr/ ./src/reliable_omr/
COPY gateway.py start.py health.py LICENSE ./
USER 10001:10001
HEALTHCHECK --interval=30s --timeout=6s --start-period=30s --retries=3 CMD ["python","health.py"]
CMD ["python","start.py"]
