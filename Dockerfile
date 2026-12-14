# Minimal reproducible environment for INDRA-IIoT.
# Build:  docker build -t indra-iiot .
# Run:    docker run --rm -it -v $(pwd)/data:/app/data -v $(pwd)/reports:/app/reports indra-iiot
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default: generate the synthetic dataset. Override the command for other steps, e.g.
#   docker run indra-iiot streamlit run dashboard/app.py --server.address=0.0.0.0
CMD ["python", "-m", "src.data.generator.generate", \
     "--config", "configs/default.yaml", "configs/synthetic.yaml", \
     "--out", "data/raw/synthetic/"]
