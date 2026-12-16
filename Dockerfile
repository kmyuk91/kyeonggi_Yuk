FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Asia/Seoul \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      fonts-nanum \
      libgeos-dev \
      libproj-dev \
      proj-data \
      proj-bin \
      libgdal-dev \
      build-essential \
      git \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip && \
    pip install numpy pandas matplotlib pillow requests cartopy

WORKDIR /github/workspace
