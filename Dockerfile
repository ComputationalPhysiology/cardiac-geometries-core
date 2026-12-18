FROM ghcr.io/fenics/dolfinx/dolfinx:nightly

WORKDIR /app

COPY . /app

RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install .

ENTRYPOINT ["geo"]
