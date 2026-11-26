# Containers and Kubernetes

The engine targets MPS on macOS. Linux containers cannot use it, so the image here runs on CPU and exists
to check packaging and monitoring wiring.

Current state on CPU: the server loads the model and serves `/health` and `/metrics`, but a completion
request never returns, because the decode loop calls `torch.mps.synchronize()` unconditionally. The health
check does not detect this.

## Docker Compose

```bash
docker compose up --build
```

Starts the API on `127.0.0.1:8000`, Prometheus on `:9090` and Grafana on `:3000` (`admin` / `admin`), all
published on the loopback interface only. The first start downloads TinyLlama (about 2 GB) into the
`hf-cache` volume. Compose configures serial mode with the prefix cache off.

## Kubernetes

```bash
docker build -t nanoserve:latest .     # the cluster must be able to pull or load this image
kubectl kustomize deploy/k8s           # render only
kubectl apply -k deploy/k8s
```

The base contains a namespace, ConfigMap, Deployment, Service and a CPU-based HorizontalPodAutoscaler
(which needs metrics-server). The manifests render with `kubectl kustomize`; they have not been verified
against a live cluster.

`k8s/servicemonitor.yaml` needs the Prometheus Operator CRDs and is not part of the base. Without the
operator, the pod carries `prometheus.io/*` scrape annotations.

Not provided: ingress, TLS, authentication, secrets, network policy and GPU scheduling. Do not expose the
API outside a trusted network.
