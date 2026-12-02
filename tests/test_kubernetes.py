from pathlib import Path

import yaml


ROOT = Path("deploy/kubernetes")


def _document(name: str):
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


def test_production_deployment_has_scaling_probes_resources_and_secrets():
    deployment = _document("deployment.yaml")
    spec = deployment["spec"]
    container = spec["template"]["spec"]["containers"][0]

    assert spec["replicas"] >= 2
    assert spec["strategy"]["type"] == "RollingUpdate"
    assert {"startupProbe", "readinessProbe", "livenessProbe", "resources"} <= set(container)
    assert container["resources"]["requests"] and container["resources"]["limits"]
    secret_names = {
        entry["name"]
        for entry in container["env"]
        if "valueFrom" in entry and "secretKeyRef" in entry["valueFrom"]
    }
    assert {"AZURE_FOUNDRY_API_KEY", "TAVILY_API_KEY", "COHERE_API_KEY", "REDIS_URL"} <= secret_names


def test_hpa_pdb_service_and_websocket_ingress_are_valid_yaml():
    hpa = _document("hpa.yaml")
    pdb = _document("pdb.yaml")
    service = _document("service.yaml")
    ingress = _document("ingress.yaml")

    assert hpa["spec"]["minReplicas"] >= 2
    assert pdb["spec"]["minAvailable"] >= 1
    assert service["spec"]["ports"][0]["targetPort"] == 8000
    annotations = ingress["metadata"]["annotations"]
    assert int(annotations["nginx.ingress.kubernetes.io/proxy-read-timeout"]) >= 300


def test_kustomize_base_lists_existing_manifests_and_kind_overlay_has_only_placeholders():
    base = _document("kustomization.yaml")
    for resource in base["resources"]:
        assert (ROOT / resource).exists(), resource
    assert "secrets.example.yaml" not in base["resources"]  # real secrets are created out of band

    overlay_dir = Path("deploy/kind")
    overlay = yaml.safe_load((overlay_dir / "kustomization.yaml").read_text(encoding="utf-8"))
    assert overlay["resources"] == ["../kubernetes", "secret.yaml"]
    secret = yaml.safe_load((overlay_dir / "secret.yaml").read_text(encoding="utf-8"))
    for key, value in secret["stringData"].items():
        if key.endswith("API_KEY") and value:
            assert value.startswith("ci-placeholder"), key
