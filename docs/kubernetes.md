# Kubernetes

The manifests in `deploy/kubernetes` define a two-replica application Deployment, Service, configurable NGINX Ingress, HPA, PDB, ConfigMap, secret example, and RWX PVC example for an immutable FAISS snapshot.

Production contract:

- Prepopulate `research-faiss-index` and mount it read-only.
- Keep `READ_ONLY_KNOWLEDGE_BASE=true`; runtime writes are rejected.
- Provide managed/external Redis and MLflow URIs. The manifests do not claim Redis HA.
- Replace the image, host, storage class, and secret placeholders.
- NGINX proxy buffering is disabled and read/send timeouts are 3600 seconds for WebSockets.

Validation performed here: both PyYAML manifest contract tests passed. Docker, kubectl, Kind, and Minikube executables were unavailable, so image smoke testing, `kubectl --dry-run`, and a cluster deployment were not performed.

```powershell
Copy-Item deploy\kubernetes\secrets.example.yaml deploy\kubernetes\secrets.yaml
Copy-Item deploy\kubernetes\faiss-pvc.example.yaml deploy\kubernetes\faiss-pvc.yaml
# Edit placeholders, then apply namespace first and remaining manifests afterward.
```
