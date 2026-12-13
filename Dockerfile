FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HARDWARE_MODE=mock \
    AUTO_MODE_DEFAULT=false \
    MQTT_ENABLED=false \
    INFERENCE_MODE=edge \
    STT_BACKEND=faster_whisper \
    WHISPER_MODEL_SIZE=tiny \
    WHISPER_COMPUTE_TYPE=int8 \
    CNN_MODEL_PATH=/app/models/language_cnn_model.pt \
    HF_HOME=/app/cache

ARG CNN_MODEL_FILE=models/language_cnn_model.pt

COPY requirements-voice.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
    && pip install --no-cache-dir -r requirements-voice.txt

COPY edge ./edge
COPY main.py ./main.py
COPY ${CNN_MODEL_FILE} ./models/language_cnn_model.pt

EXPOSE 5000
CMD ["python", "main.py"]
