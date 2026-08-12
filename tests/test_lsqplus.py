import torch
from torch import nn

import pytest

from ai_isp.quantization.lsqplus_qat import (
    LearnableInt8FakeQuant,
    QatPolicy,
    calibrate_qat_model,
    prepare_qat_model,
)
from ai_isp.models import build_mobile_nafnet_w16
from ai_isp.quantization.ptq_validate import validate_ptq_tensor


def test_lsqplus_initialization_and_audit() -> None:
    value = torch.linspace(-0.2, 1.0, 1000)
    quantizer = LearnableInt8FakeQuant(symmetric=False, learnable_offset=True)
    quantizer.initialize_from(value)
    output = quantizer(value)
    assert output.shape == value.shape
    assert torch.isfinite(output).all()
    audit = quantizer.audit()
    assert audit["scale"] > 0
    report = validate_ptq_tensor(value)
    assert report["max_abs_error"] < 0.01


def test_symmetric_weight_quantizer_forces_zero_offset() -> None:
    quantizer = LearnableInt8FakeQuant(symmetric=True, learnable_offset=True)
    quantizer.initialize_from(torch.randn(100))
    assert quantizer.audit()["offset"] == 0.0
    assert not quantizer.offset.requires_grad


def test_calibration_resets_provisional_saturation_history() -> None:
    quantizer = LearnableInt8FakeQuant()
    quantizer.initialize_from(torch.tensor([-1.0, 1.0]))
    quantizer(torch.tensor([-100.0, 100.0]))
    assert float(quantizer.max_saturation_rate) > 0.0
    quantizer.enable_observer(True)
    quantizer(torch.tensor([-1.0, 1.0]))
    quantizer(torch.tensor([-100.0, 100.0]))
    quantizer.finalize_calibration((100.0,))
    assert float(quantizer.last_saturation_rate) == 0.0
    assert float(quantizer.max_saturation_rate) == 0.0


def test_int8_only_api_rejects_bits_argument_and_non_w8a8_policy() -> None:
    with pytest.raises(TypeError):
        LearnableInt8FakeQuant(bits=4)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="W8A8"):
        QatPolicy(weight_bits=4)


def test_per_channel_lsq_gradient_factor_uses_elements_per_output_channel() -> None:
    weight = torch.randn(8, 4, 3, 3)
    quantizer = LearnableInt8FakeQuant(
        symmetric=True, learnable_offset=False, channel_count=8
    )
    quantizer.initialize_from(weight)
    quantizer(weight)
    audit = quantizer.audit()
    assert audit["gradient_element_count"] == 4 * 3 * 3
    expected = 1.0 / (36 * 127) ** 0.5
    assert audit["gradient_factor"] == pytest.approx(expected, rel=1e-7)


def test_q0_bypasses_activation_and_weight_fake_quant_then_initializes_q1_grid() -> None:
    torch.manual_seed(7)
    fp_model = build_mobile_nafnet_w16().eval()
    qat_model = prepare_qat_model(fp_model, QatPolicy()).eval()
    image = torch.rand(1, 4, 16, 16)
    condition = torch.rand(1, 24)
    condition[:, 23] = 1.0
    with torch.no_grad():
        fp_output = fp_model(image, condition)

    first_qat_conv = next(module for module in qat_model.modules() if hasattr(module, "weight_quant"))
    assert bool(first_qat_conv.weight_quant.initialized) is False

    snapshots: list[tuple[bool, bool, bool]] = []
    hook = first_qat_conv.register_forward_pre_hook(
        lambda module, inputs: snapshots.append(
            (
                bool(module.input_quant.fake_quant_enabled),
                bool(module.weight_quant.fake_quant_enabled),
                bool(module.output_quant.fake_quant_enabled),
            )
        )
    )
    report = calibrate_qat_model(qat_model, [(image, condition)])
    hook.remove()
    with torch.no_grad():
        for quantizer in (first_qat_conv.input_quant, first_qat_conv.weight_quant, first_qat_conv.output_quant):
            quantizer.enable_fake_quant(False)
        q0_shadow_output = qat_model(image, condition)
    assert snapshots and snapshots[0] == (False, False, False)
    assert torch.equal(fp_output, q0_shadow_output)
    assert bool(first_qat_conv.weight_quant.initialized) is True
    assert all(item["q0_fake_quant_bypassed"] is True for item in report.values())
