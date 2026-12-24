ARG RUST_IMAGE=rust:1-bookworm
ARG DEBIAN_IMAGE=debian:bookworm-slim

FROM ${RUST_IMAGE} AS builder
WORKDIR /src

COPY Cargo.toml Cargo.lock README.md ./
COPY crates/ crates/
COPY tests/ tests/
COPY benchmarks/ benchmarks/

RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=locked \
    cargo build --release --locked -p tg-server \
      --features tg-server/gpu,tg-server/flight,tg-server/postgres,tg-server/redb,tg-server/object-store \
 && /src/target/release/tidegraphd --version

FROM ${DEBIAN_IMAGE} AS runtime
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates tini \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 10001 tidegraph \
 && useradd --system --uid 10001 --gid 10001 --home-dir /data --no-create-home --shell /usr/sbin/nologin tidegraph \
 && mkdir -p /data/spaces \
 && chown -R 10001:10001 /data

COPY --from=builder /src/target/release/tidegraphd /usr/local/bin/tidegraphd

ENV TIDEGRAPH_LISTEN=0.0.0.0:7687 \
    TIDEGRAPH_META_DB=/data/meta.redb \
    TIDEGRAPH_CACHE_DIR=/data/spaces \
    TIDEGRAPH_MAX_RESIDENT_SPACES=128 \
    TIDEGRAPH_IDLE_TTL_SEC=1800 \
    TIDEGRAPH_ENGINE=auto

WORKDIR /data
VOLUME ["/data"]
EXPOSE 7687
USER 10001:10001

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
  CMD ["/usr/local/bin/tidegraphd", "healthcheck"]

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/tidegraphd"]
