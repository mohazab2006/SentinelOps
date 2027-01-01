# The lab's own images. "lab" holds every server and the programs that look after
# them; "watcher" runs the rules, which need the rest of the package and numpy.
FROM coredns/coredns:1.15.0 AS coredns

FROM python:3.12.16-slim AS base
RUN useradd --no-create-home --uid 10001 lab
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

FROM base AS lab
RUN apt-get update \
    && apt-get install -y --no-install-recommends postgresql-common \
    && echo "create_main_cluster = false" >> /etc/postgresql-common/createcluster.conf \
    && apt-get install -y --no-install-recommends nginx postgresql postgresql-client \
    && ln -s /usr/lib/postgresql/*/bin /opt/postgres \
    && rm -rf /var/lib/apt/lists/*
ENV PATH=/opt/postgres:$PATH
COPY --from=coredns /coredns /tmp/coredns
# cp drops the binary's file capability, which would stop it from starting in a
# container that has no capabilities. Port 5300 doesn't need it.
RUN cp /tmp/coredns /usr/local/bin/coredns && rm /tmp/coredns \
    && printf '#!/bin/sh\nexec python -m sentinelops.live.ops "$@"\n' > /usr/local/bin/ops \
    && printf '#!/bin/sh\nexec python -m sentinelops.live.sabotage "$@"\n' > /usr/local/bin/sabotage \
    && chmod +x /usr/local/bin/ops /usr/local/bin/sabotage \
    && mkdir -p /data /opt/template && chown lab /data /opt/template
COPY --chown=lab live/templates /opt/template
USER lab
RUN initdb -D /opt/template/db/data -U lab --auth=trust --wal-segsize=1 -E UTF8 --no-locale \
    && pg_ctl -D /opt/template/db/data -w -o "-k /tmp -c listen_addresses=" start \
    && psql -h /tmp -d postgres -v ON_ERROR_STOP=1 -qf /opt/template/db/seed.sql \
    && pg_ctl -D /opt/template/db/data -w stop && rm /opt/template/db/seed.sql
COPY live/services.toml /etc/sentinelops/services.toml
COPY src/sentinelops/__init__.py /app/sentinelops/
COPY src/sentinelops/live /app/sentinelops/live

FROM base AS watcher
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.4.6
COPY src/sentinelops /app/sentinelops
USER lab
