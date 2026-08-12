from pathlib import Path

import pytest

from ai_isp.export.om_release import (
    V7_REQUIRED_ARTIFACTS,
    build_v7_engineering_manifest,
    promote_v7_manifest,
)


def test_v7_manifest_contains_fixed_topology_hashes_and_fails_closed(tmp_path: Path) -> None:
    artifacts = {}
    for name in V7_REQUIRED_ARTIFACTS:
        filename = "model_v7_0_mixed_qat.safetensors" if name == "weights" else f"{name}.json"
        path = tmp_path / filename
        content = '{"fixed_topology_id":"V7-FIXED-16x32x48x112","feature_channels":[16,32,48,112],"parameter_count":695284,"macs_at_release_shape":31004354048}' if name == "topology" else name
        path.write_text(content, encoding="utf-8")
        artifacts[name] = path
    manifest = build_v7_engineering_manifest(tmp_path / "model_manifest_v7_0.json", artifacts)
    assert manifest["v7_0_architecture_frozen"] is True
    assert manifest["fixed_topology_id"] == "V7-FIXED-16x32x48x112"
    assert manifest["topology_selection_complete"] is True
    assert manifest["lite_sca_target_pending"] is True
    assert manifest["dynamic_affine_target_pending"] is True
    assert manifest["target_validated"] is False
    assert manifest["release_ready"] is False
    assert manifest["smoke_only"] is False
    assert manifest["unpack_profile_hash"]
    assert manifest["bpc_profile_hash"]
    assert manifest["lsc_profile_hash"]
    evidence = {
        "real_ryyb_quality": True,
        "bpc_contract": True,
        "lite_sca_no_fallback": False,
        "dynamic_affine_no_fp16_fallback": False,
        "npu_coverage_100_percent": True,
        "latency_6_8_9_10ms": True,
        "photo_preview_30fps": True,
        "dmabuf_contract": True,
        "power_thermal_stability": True,
        "ten_thousand_frames": True,
        "rollback_verified": True,
    }
    with pytest.raises(RuntimeError):
        promote_v7_manifest(manifest, evidence)
