FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-embeddings.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# Optional: build with  --build-arg WITH_EMBEDDINGS=1  (adds ~2 GB: PyTorch + model)
ARG WITH_EMBEDDINGS=0
RUN if [ "$WITH_EMBEDDINGS" = "1" ]; then pip install --no-cache-dir -r requirements-embeddings.txt; fi
COPY . .
ENV DATA_DIR=/data
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
