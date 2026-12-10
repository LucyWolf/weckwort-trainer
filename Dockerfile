FROM python:3.11-slim
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
 && python -c "from openwakeword.utils import download_models; download_models(['hey_jarvis','alexa','hey_mycroft','hey_rhasspy'])" \
 && useradd -u 1000 -m weckwort && mkdir /data && chown weckwort /data
COPY app/ /app/
USER weckwort
VOLUME /data
EXPOSE 8750 10400
CMD ["python", "-u", "/app/main.py"]
