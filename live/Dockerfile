# One image for the lab's DNS servers and its traffic generator.
FROM coredns/coredns:1.15.0 AS coredns

FROM python:3.12.16-slim
COPY --from=coredns /coredns /tmp/coredns
# cp drops the binary's file capability, which would stop it from starting in a
# container that has no capabilities. Port 5300 doesn't need it.
RUN cp /tmp/coredns /usr/local/bin/coredns && rm /tmp/coredns \
    && useradd --system --uid 10001 lab
COPY live/Corefile live/lab.test.zone /etc/coredns/
COPY src/sentinelops/live /app/live
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER lab
