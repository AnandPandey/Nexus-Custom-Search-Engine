FROM python:3.12-slim
WORKDIR /app/backend
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home nexus && mkdir /data && chown nexus /data
USER nexus
# The data rarely changes, so it comes before the code: then a new version builds quickly.
COPY deploy /app/deploy
RUN python /app/deploy/fetch_data.py /app/deploy/data.json /data
COPY backend/nexus nexus
COPY backend/main.py .
COPY frontend /app/frontend
ENV NEXUS_DATA_DIR=/data
# By default every thread gets a memory pool of its own, and 20 visitors at once needed
# more than the 512 MB of a small server.
ENV MALLOC_ARENA_MAX=2
# Hosting services choose the port.
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port $PORT"]
