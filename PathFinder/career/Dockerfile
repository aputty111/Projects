FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt 'psycopg[binary]>=3.2,<4' && useradd -m counselor && chown counselor /srv
COPY *.py *.csv sources.json gold.json index.html ui.js ./
COPY guides ./guides
USER counselor
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health',timeout=4)"
CMD ["sh","-c","python engine.py && exec uvicorn app:app --host 0.0.0.0 --port 8000"]
