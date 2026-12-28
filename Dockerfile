# Multi-stage build for minimal final image
# Stage 1: Build the Rust binary with all native dependencies
FROM rust:1-slim-bookworm AS builder

# Install build dependencies:
#   g++ / clang-14  — C++ compiler for RocksDB (cc-rs looks for "c++")
#   llvm-14         — libclang for bindgen
#   cmake / make    — native dep build systems
#   libssl-dev      — OpenSSL headers for TLS
#   unzip           — the ONNX Runtime NuGet package is a zip
RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config \
    libssl-dev \
    llvm-14 \
    libclang-14-dev \
    clang-14 \
    g++ \
    make \
    curl \
    unzip \
    cmake \
    && rustup component add rustfmt \
    && rm -rf /var/lib/apt/lists/*

ENV LIBCLANG_PATH=/usr/lib/llvm-14/lib

WORKDIR /app

# Copy manifests first for Docker layer caching, with the path dependency they name
COPY Cargo.toml Cargo.lock ./
COPY status-core ./status-core

# Download ONNX Runtime for embedding model inference (cacheable independent of source).
# Microsoft removed the microsoft/onnxruntime GitHub releases in November 2026; the NuGet package
# carries the same linux-x64 build. Both pins match src/embeddings/downloader.rs.
ARG ORT_VERSION=1.23.2
ARG ORT_NUPKG_SHA256=25fe172f7fcdf34f2b5b02c8b997f6b88abc282956849d4af4335af23d0c4e4a
ARG ORT_LIB_SHA256=13ab8084954fa4a47c777880180b90810d6020f021441395712b48a75b74c68b
RUN curl -fsSL -o ort.nupkg "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ORT_VERSION}/microsoft.ml.onnxruntime.${ORT_VERSION}.nupkg" \
    && echo "${ORT_NUPKG_SHA256}  ort.nupkg" | sha256sum -c - \
    && unzip -p ort.nupkg runtimes/linux-x64/native/libonnxruntime.so > /usr/local/lib/libonnxruntime.so \
    && echo "${ORT_LIB_SHA256}  /usr/local/lib/libonnxruntime.so" | sha256sum -c - \
    && ldconfig \
    && rm -f ort.nupkg

ENV ORT_DYLIB_PATH=/usr/local/lib/libonnxruntime.so

# Create dummy sources to build and cache dependencies
RUN mkdir -p src benches tests \
    && echo "fn main() {}" > src/main.rs \
    && echo "fn main() {}" > src/cli.rs \
    && touch src/lib.rs \
    && awk -F '"' '/name = ".*benchmarks"/ {print "echo \"fn main() {}\" > benches/" $2 ".rs"}' Cargo.toml | sh \
    && touch tests/dummy.rs \
    && cargo build --release \
    && rm -rf src benches tests

# Copy source and all paths referenced by Cargo.toml (benches, tests)
COPY src ./src
COPY benches ./benches
COPY tests ./tests

# Update modification time to ensure Cargo rebuilds the application
RUN touch src/main.rs src/cli.rs src/lib.rs

# Build release binary
RUN cargo build --release

# Stage 2: Minimal runtime image
FROM debian:bookworm-slim

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libssl3 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -u 1000 veld && \
    mkdir -p /data && \
    chown -R veld:veld /data

# Copy binary and ONNX Runtime from builder
COPY --from=builder /app/target/release/veld /usr/local/bin/veld
COPY --from=builder /usr/local/lib/libonnxruntime.so /usr/local/lib/libonnxruntime.so
RUN ldconfig

# Switch to non-root user
USER veld

# Set working directory
WORKDIR /data

# Expose default port
EXPOSE 3030

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=40s --retries=3 \
  CMD curl -f http://localhost:3030/health || exit 1

# Set environment variables
ENV RUST_LOG=info \
    VELD_HOST=0.0.0.0 \
    VELD_PORT=3030 \
    VELD_MEMORY_PATH=/data \
    LD_LIBRARY_PATH=/usr/local/lib

# Run the binary
CMD ["veld"]
