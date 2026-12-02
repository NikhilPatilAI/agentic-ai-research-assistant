"""Frozen evaluation sets must not change after approval."""

import hashlib
import json
from pathlib import Path


def test_frozen_datasets_match_their_recorded_sha256():
    registry = json.loads(Path("evaluation/frozen_datasets.json").read_text(encoding="utf-8"))
    for dataset in registry["datasets"]:
        digest = hashlib.sha256(Path(dataset["path"]).read_bytes()).hexdigest()
        assert digest == dataset["sha256"], f"{dataset['name']} changed after it was frozen"


def test_ragas_v2_has_the_approved_composition():
    cases = json.loads(Path("evaluation/e2e_rag_dataset_v2.json").read_text(encoding="utf-8"))["cases"]
    categories = {case["category"] for case in cases}
    assert len(cases) == 44 and len({case["id"] for case in cases}) == 44
    assert categories == {"factual_retrieval", "long_context", "multi_hop", "unanswerable"}
    assert all(case["expected_behavior"] == "refuse" for case in cases if case["category"] == "unanswerable")
