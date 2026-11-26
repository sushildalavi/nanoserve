# Monitoring

Prometheus and Grafana configuration for the API's `/metrics` endpoint.

## Local (Homebrew)

```bash
brew install prometheus grafana
make serve      # one terminal
make observe    # another; Ctrl-C stops both processes
```

The dashboard is at <http://127.0.0.1:3000/d/nanoserve/nanoserve> (`admin` / `admin`). Both services are
bound to the loopback interface. Data and logs go to `ops/data/`, which is not tracked.

## Docker Compose

See [deploy/README.md](../deploy/README.md). It uses `prometheus.docker.yml`, which scrapes the API by
service name.

## Files

| File | Purpose |
| --- | --- |
| `prometheus.yml`, `prometheus.docker.yml` | Scrape configuration, 5 s interval |
| `grafana/provisioning/datasources/` | Prometheus datasource; the URL comes from `NANOSERVE_PROMETHEUS_URL` |
| `grafana/provisioning/dashboards/` | Loads dashboards from `NANOSERVE_DASHBOARDS_PATH` |
| `grafana/dashboards/nanoserve.json` | Serving, latency, throughput and prefix-cache panels |

The input half of the token-rate panel stays at zero because the server does not count input tokens yet.
Dashboard edits made in the browser are not written back to the JSON file.
