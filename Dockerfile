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

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --upgrade pip && \
    if [ -s /tmp/requirements.txt ]; then \
      pip install -r /tmp/requirements.txt; \
    else \
      pip install numpy pandas matplotlib pillow requests cartopy; \
    fi

WORKDIR /github/workspace
