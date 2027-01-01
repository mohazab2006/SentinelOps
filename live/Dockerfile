# The lab's own images. "lab" runs the DNS servers and the traffic generator;
# "watcher" runs the rules, which need the rest of the package and numpy.
FROM coredns/coredns:1.15.0 AS coredns

FROM python:3.12.16-slim AS base
RUN useradd --no-create-home --uid 10001 lab
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

FROM base AS lab
COPY --from=coredns /coredns /tmp/coredns
# cp drops the binary's file capability, which would stop it from starting in a
# container that has no capabilities. Port 5300 doesn't need it.
RUN cp /tmp/coredns /usr/local/bin/coredns && rm /tmp/coredns
COPY live/Corefile live/lab.test.zone /etc/coredns/
COPY src/sentinelops/live/keeper.py src/sentinelops/live/traffic.py /app/live/
USER lab

FROM base AS watcher
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.4.6
COPY src/sentinelops /app/sentinelops
USER lab
