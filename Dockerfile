FROM python:3.12-slim
# libsndfile for WAV I/O, ffmpeg so uploads in browser formats (webm/ogg/m4a) also work
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY core/requirements.txt core/requirements.txt
RUN pip install --no-cache-dir -r core/requirements.txt
# Optional voiceprint check for second_voice (ONNX Runtime + 26.5 MB WeSpeaker model, CC BY 4.0).
# Build with --build-arg LEHJA_VOICEPRINT=0 to skip it; a failed download is not an error.
ARG LEHJA_VOICEPRINT=1
COPY core/requirements-voices.txt core/fetch_models.py core/
RUN if [ "$LEHJA_VOICEPRINT" = "1" ]; then pip install --no-cache-dir -r core/requirements-voices.txt \
    && python core/fetch_models.py /app/models/voxceleb_resnet34.onnx; fi
COPY core core
COPY web web
COPY bench bench
ENV LEHJA_DATA_DIR=/app/data \
    LEHJA_WEB_DIR=/app/web \
    LEHJA_BENCH_RESULTS=/app/bench/results.json \
    LEHJA_SPEAKER_MODEL=/app/models/voxceleb_resnet34.onnx \
    PYTHONUNBUFFERED=1
WORKDIR /app/core
EXPOSE 3000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:3000/api/health')" || exit 1
CMD ["sh", "-c", "uvicorn lehja.api:app --host 0.0.0.0 --port ${PORT:-3000}"]
