import hashlib
import json
from pathlib import Path

import yaml

from ai_isp.runtime.profiles import FIXED_RYYB_PROFILE


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_all_project_json_and_yaml_are_parseable() -> None:
    roots = (Path("configs"), Path("artifacts"))
    for root in roots:
        for path in root.rglob("*.json"):
            json.loads(path.read_text(encoding="utf-8"))
    for path in Path("configs").rglob("*.yaml"):
        yaml.safe_load(path.read_text(encoding="utf-8"))


def test_condition_and_profile_config_match_code() -> None:
    condition = json.loads(Path("configs/release/condition_schema_v2.json").read_text(encoding="utf-8"))
    assert condition["shape"] == [1, 24]
    assert [field["index"] for field in condition["fields"]] == list(range(24))
    runtime = json.loads(Path("configs/runtime/dark_preview_profiles.json").read_text(encoding="utf-8"))
    assert len(runtime["profiles"]) == 1
    item = runtime["profiles"][0]
    profile = FIXED_RYYB_PROFILE
    assert item["id"] == profile.profile_id
    assert (item["valid_width"], item["valid_height"]) == (profile.valid_width, profile.valid_height)
    assert (item["raw_width"], item["raw_height"]) == (profile.raw_width, profile.raw_height)


def test_engineering_manifest_is_safe_and_hashes_local_artifacts() -> None:
    root = Path("artifacts/v6_3_cpu_smoke/release_v6_3")
    manifest = json.loads((root / "model_manifest_v6_3.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == "6.3.0-engineering"
    assert manifest["v6_3_architecture_frozen"] is True
    assert manifest["development_selected"] is False
    assert manifest["target_validated"] is False
    assert manifest["release_ready"] is False
    assert manifest["om"]["available"] is False
    assert manifest["artifact_layout"] == "single_static_ryyb_4x3_v6_3_smoke"
    assert manifest["input"]["condition"]["cast_count"] == 1
    required_tracked = {
        "condition_schema", "sensor_profiles", "bpc_profiles", "raw_domain_profile",
        "quant_policy", "topology", "development_selection", "lite_sca_audit",
        "dynamic_affine_audit", "onnx_export_report", "atc_compile_report",
    }
    for key in required_tracked:
        item = manifest["artifacts"][key]
        path = root / item["path"]
        assert path.is_file(), key
        assert _sha256(path) == item["sha256"]
    for item in manifest["artifacts"].values():
        path = root / item["path"]
        if path.is_file():
            assert _sha256(path) == item["sha256"]
