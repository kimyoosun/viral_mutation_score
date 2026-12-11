FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1     DEBIAN_FRONTEND=noninteractive     PYTHONPATH=/app:/app/MSA_Pairformer:/app/interactome

WORKDIR /app

# System dependencies (hhsuite for MSA filtering)
RUN apt-get update && apt-get install -y --no-install-recommends     hhsuite     git     curl     && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir     biopython==1.85     biotite==1.6.0     einops==0.8.2     einx==0.3.0     jaxtyping==0.3.9     matplotlib==3.10.8     numpy     pandas     requests     scipy     peft     transformers==4.48.1     tqdm     streamlit     altair

# Copy repository contents
COPY . /app

EXPOSE 8502

# Default: Launch IIFA Virus Mutation Risk Dashboard
CMD [streamlit, run, dashboard/app_display.py, --server.port=8502, --server.address=0.0.0.0, --server.headless=true]
