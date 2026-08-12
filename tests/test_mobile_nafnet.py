import torch

from ai_isp.models.mobile_nafnet import (
    LiteSCA, MobileNAFBlockDW, build_mobile_nafnet_w16, build_mobile_nafnet_v7_fixed
)


def test_model_shape_parameter_budget_and_strength_zero() -> None:
    model = build_mobile_nafnet_w16().eval()
    image = torch.rand(1, 4, 32, 48)
    condition = torch.rand(1, 24)
    condition[:, 23] = 1.0
    with torch.no_grad():
        output = model(image, condition)
    assert output.shape == image.shape
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    assert parameter_count == 947_300
    lite_sca_names = [name for name, module in model.named_modules() if isinstance(module, LiteSCA)]
    assert len(lite_sca_names) == 8
    assert all(name.startswith(("encoders.2.", "middle.")) for name in lite_sca_names)
    assert len(model.middle) == 4
    assert not any("layernorm" in module.__class__.__name__.lower() for module in model.modules())
    assert all(
        not isinstance(block.lite_sca, LiteSCA)
        for container in (model.encoders[0], model.encoders[1], *model.decoders)
        for block in container
        if isinstance(block, MobileNAFBlockDW)
    )
    condition[:, 23] = 0.0
    with torch.no_grad():
        zero_output = model(image, condition)
    assert torch.count_nonzero(zero_output) == 0
    assert torch.equal(model.denoise(image, zero_output), image)


def test_invalid_spatial_multiple_is_rejected() -> None:
    model = build_mobile_nafnet_w16()
    try:
        model(torch.rand(1, 4, 31, 32), torch.rand(1, 24))
    except ValueError as error:
        assert "8" in str(error)
    else:
        raise AssertionError("非法 Shape 未被拒绝")


def test_v7_fixed_release_model_has_frozen_widths_heads_params_and_macs() -> None:
    model = build_mobile_nafnet_v7_fixed()
    assert model.topology_manifest()["feature_channels"] == [16, 32, 48, 112]
    assert [head.out_features for head in model.condition_encoder.heads] == [64, 96, 224]
    assert sum(parameter.numel() for parameter in model.parameters()) == 695_284
