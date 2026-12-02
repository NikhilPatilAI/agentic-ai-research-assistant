# Kubernetes

The manifests in `deploy/kubernetes` define a two-replica application Deployment, Service, configurable NGINX Ingress, HPA, PDB, ConfigMap, secret example, and RWX PVC example for an immutable FAISS snapshot.

Production contract:

- Prepopulate `research-faiss-index` and mount it read-only.
- Keep `READ_ONLY_KNOWLEDGE_BASE=true`; runtime writes are rejected.
- Provide managed/external Redis and MLflow URIs. The manifests do not claim Redis HA.
- Replace the image, host, storage class, and secret placeholders.
- NGINX proxy buffering is disabled and read/send timeouts are 3600 seconds for WebSockets.

Validation: CI deploys the manifests to a local kind cluster on every push. It builds the image,
applies `deploy/kind` (the production base in `deploy/kubernetes` plus an overlay with the CI
image, one replica, an empty index volume and placeholder secrets), waits for the readiness probe
and calls `/health` and `/health/ready` through the Service. First passing run: 2026-12-02,
[evidence](../evaluation/results/deployment/kind_ci_20261202.json). Not covered: a cloud cluster,
an ingress controller, real Redis, real model keys and load.

Apply to your own cluster with kustomize after creating the Secret and the index volume claim:

```bash
kubectl apply -k deploy/kubernetes
```

PowerShell, to start from the examples:

```powershell
Copy-Item deploy\kubernetes\secrets.example.yaml deploy\kubernetes\secrets.yaml
Copy-Item deploy\kubernetes\faiss-pvc.example.yaml deploy\kubernetes\faiss-pvc.yaml
# Edit placeholders, then apply namespace first and remaining manifests afterward.
```
