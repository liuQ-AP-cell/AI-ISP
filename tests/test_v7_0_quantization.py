import torch

from ai_isp.models import LiteSCA, build_mobile_nafnet_w16
from ai_isp.quantization import (
    QatPolicy,
    audit_film_quantization,
    audit_dynamic_affine_equivalence,
    audit_lite_sca_quantization,
    prepare_qat_model,
)


def test_v7_fixed_mixed_precision_preserves_fp16_islands_and_quantizes_dynamic_affine() -> None:
    model = prepare_qat_model(build_mobile_nafnet_w16(), QatPolicy())
    assert model.intro.__class__.__name__ == "Conv2d"
    assert model.ending.__class__.__name__ == "Conv2d"
    assert model.condition_encoder.trunk[0].__class__.__name__ == "Linear"
    assert model.encoders[0][0].spatial_expand.__class__.__name__ == "QatConv2d"
    assert model.film_stage2.feature_quant.__class__.__name__ == "Identity"
    assert model.film_stage3.feature_quant.__class__.__name__ == "LearnableInt8FakeQuant"
    assert model.film_middle.beta_quant.__class__.__name__ == "LearnableInt8FakeQuant"
    assert model.encoders[0][0].spatial_residual_quant.__class__.__name__ == "Identity"
    assert model.encoders[0][0].channel_residual_quant.__class__.__name__ == "Identity"
    lite_sca = [module for module in model.modules() if isinstance(module, LiteSCA)]
    assert len(lite_sca) == 8
    audit = audit_lite_sca_quantization(model)
    assert audit["all_quantized"] is True
    assert audit["target_fusion_pending"] is True


def test_dynamic_affine_integer_reference_matches_fakequant_requant() -> None:
    torch.manual_seed(8)
    feature = torch.randn(1, 16, 4, 4) * 0.2
    gamma = 1.0 + torch.randn(1, 16, 1, 1) * 0.02
    beta = torch.randn(1, 16, 1, 1) * 0.01
    report = audit_dynamic_affine_equivalence(feature, gamma, beta)
    assert report["integer"]["int32_overflow"] is False
    assert report["max_abs_error"] < 0.01
    assert report["dynamic_affine_target_pending"] is True


def test_film_audit_measures_real_stage3_and_middle_three_paths() -> None:
    torch.manual_seed(9)
    fp_model = build_mobile_nafnet_w16().eval()
    model = prepare_qat_model(fp_model, QatPolicy()).eval()
    image = torch.rand(2, 4, 16, 16)
    condition = torch.full((2, 24), 0.5)
    condition[:, 10:22] = 0.0
    condition[0, (10, 14, 18)] = 1.0
    condition[1, (12, 15, 20)] = 1.0
    condition[:, 22:24] = 1.0
    report = audit_film_quantization(fp_model, model, [(image, condition)])
    assert report["audit_semantics"] == "stage3_middle_fp_fakequant_integer_three_path"
    assert report["condition_encoder_health"]["protected_fp16_only"] is True
    for stage in ("stage3", "middle"):
        for camera in ("main", "tele"):
            item = report["stages"][stage][camera]
            assert item["sample_count"] == 1
            assert "feature.fp_vs_fakequant" in item["metrics"]
            assert "gamma.fp_vs_fakequant" in item["metrics"]
            assert "beta.fp_vs_fakequant" in item["metrics"]
            assert "output.fakequant_vs_integer" in item["metrics"]
            assert item["int32_overflow"] is False
