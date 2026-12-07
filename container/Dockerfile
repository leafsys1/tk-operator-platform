FROM node:24.22.3-bookworm-slim@sha256:873f586f3794f52281bd039bf02c048a0be08fde619338f9941bad1eb6b34530 AS frontend
WORKDIR /build
COPY operator/web/package*.json ./
RUN npm ci --no-audit --no-fund
COPY operator/web/ ./
RUN npm run build

FROM node:24.22.3-bookworm-slim@sha256:873f586f3794f52281bd039bf02c048a0be08fde619338f9941bad1eb6b34530 AS harness
WORKDIR /dsh
COPY container/package.json container/pnpm-lock.yaml ./
RUN --mount=type=cache,id=tk-dsh-pnpm-10,target=/pnpm/store \
    corepack pnpm install --frozen-lockfile --prod --store-dir /pnpm/store \
    --network-concurrency 20 --fetch-retries 2 --fetch-retry-mintimeout 1000 --fetch-timeout 45000

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/toolchain
WORKDIR /opt/toolchain
COPY container/requirements.txt /tmp/requirements/requirements.txt
COPY container/operator-requirements.txt /tmp/operator-requirements.txt
RUN pip install --no-cache-dir -r /tmp/operator-requirements.txt -r /tmp/requirements/requirements.txt \
    && groupadd -g 11001 agent && useradd -u 11001 -g 11001 -M -d /work/agent agent
COPY --from=frontend /usr/local/bin/node /usr/local/bin/node
COPY --from=harness /dsh /opt/dsh
RUN ln -s /opt/dsh/node_modules/@deepseek-ai/dsh/lib/bin.js /usr/local/bin/dsh && dsh --version
COPY --chmod=0644 operator/scripts/cannbot_dsh_launcher.py /opt/toolchain/cannbot_launcher.py
COPY --chmod=0755 container/cannbot /usr/local/bin/cannbot
COPY control/ control/
COPY --chmod=0555 container/model-skills/ model-skills/
COPY site/ site/
COPY shell/tanku-logo.png site/tanku-logo.png
COPY model-platform/app.py model-platform/agent_bridge.py legacy/model/
COPY model-platform/static/ legacy/model/static/
COPY operator/backend/ legacy/operator/backend/
COPY operator/ops/dsh/ legacy/operator/ops/dsh/
COPY operator/ops/workspace-template/ legacy/operator/ops/workspace-template/
COPY --from=frontend /build/dist legacy/operator/web/dist/
COPY --chmod=0755 container/compute /usr/local/bin/compute
RUN chmod -R a+rX /opt/toolchain/control
ARG TOOLCHAIN_REVISION
LABEL org.opencontainers.image.source="https://github.com/leafsys1/tk-operator-platform" \
      org.opencontainers.image.version="1.1.20" \
      org.opencontainers.image.revision="${TOOLCHAIN_REVISION}"
EXPOSE 18080
CMD ["python", "-m", "control.web"]
