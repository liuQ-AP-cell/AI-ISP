"""V7.0 INT8-only LSQ/LSQ+ 量化感知训练、校准、Q/DQ 与审计。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import math
from typing import Iterable

import torch
import torch.nn.functional as functional
from torch import nn

from ai_isp.models.mobile_nafnet import FiLMAffine, LiteSCA, MobileNAFBlockDW
from ai_isp.models.static_simple_gate import StaticSimpleGate


def round_ste(value: torch.Tensor) -> torch.Tensor:
    """前向取整、反向恒等的 Straight-Through Estimator。"""

    return value + (torch.round(value) - value).detach()


def grad_scale(value: torch.Tensor, factor: float) -> torch.Tensor:
    """前向保持原值，把反向梯度缩放为 LSQ 规定的量级。"""

    return (value - value * factor).detach() + value * factor


class _QdqExportFunction(torch.autograd.Function):
    """Eager 执行 Fake Quant，ONNX 导出显式 QuantizeLinear/DequantizeLinear。"""

    @staticmethod
    def forward(ctx, value: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, axis: int):
        scale = scale.clamp_min(1e-8)
        if axis < 0:
            quantized = torch.round(value / scale) + zero_point.to(value.dtype)
            quantized = quantized.clamp(-128, 127)
            return (quantized - zero_point.to(value.dtype)) * scale
        shape = [1] * value.ndim
        shape[axis] = scale.numel()
        view_scale = scale.reshape(shape)
        view_zero = zero_point.to(value.dtype).reshape(shape)
        quantized = (torch.round(value / view_scale) + view_zero).clamp(-128, 127)
        return (quantized - view_zero) * view_scale

    @staticmethod
    def symbolic(graph, value, scale, zero_point, axis):
        if axis < 0:
            quantized = graph.op("QuantizeLinear", value, scale, zero_point)
            return graph.op("DequantizeLinear", quantized, scale, zero_point)
        quantized = graph.op("QuantizeLinear", value, scale, zero_point, axis_i=axis)
        return graph.op("DequantizeLinear", quantized, scale, zero_point, axis_i=axis)


class LearnableInt8FakeQuant(nn.Module):
    """训练、整数参考和 ONNX 导出语义一致的 INT8-only 量化器。"""

    def __init__(
        self,
        symmetric: bool = False,
        learnable_offset: bool = True,
        channel_count: int | None = None,
        channel_axis: int = 0,
        observer_max_samples: int = 65536,
    ) -> None:
        super().__init__()
        self.bits = 8
        self.symmetric = symmetric
        self.channel_axis = channel_axis if channel_count is not None else -1
        self.qmin = -128
        self.qmax = 127
        shape = (channel_count,) if channel_count is not None else ()
        self.log_scale = nn.Parameter(torch.full(shape, -4.0))
        self.offset = nn.Parameter(
            torch.zeros(shape), requires_grad=(learnable_offset and not symmetric)
        )
        self.register_buffer("initialized", torch.tensor(False))
        self.register_buffer("observer_enabled", torch.tensor(False))
        self.register_buffer("fake_quant_enabled", torch.tensor(True))
        self.register_buffer("export_mode", torch.tensor(False))
        self.register_buffer("frozen_scale", torch.ones(shape))
        self.register_buffer("frozen_zero_point", torch.zeros(shape, dtype=torch.int8))
        self.register_buffer("last_saturation_rate", torch.tensor(0.0))
        self.register_buffer("max_saturation_rate", torch.tensor(0.0))
        self.register_buffer("last_gradient_factor", torch.tensor(0.0))
        self.register_buffer("gradient_element_count", torch.tensor(0, dtype=torch.int64))
        self.observer_max_samples = int(observer_max_samples)
        self._samples: list[torch.Tensor] = []
        self._observe_calls = 0

    @property
    def scale(self) -> torch.Tensor:
        return functional.softplus(self.log_scale).clamp_min(1e-8)

    def _reshape(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = self.scale
        offset = torch.zeros_like(self.offset) if self.symmetric else self.offset
        if self.channel_axis < 0:
            return scale, offset
        shape = [1] * value.ndim
        shape[self.channel_axis] = scale.numel()
        return scale.reshape(shape), offset.reshape(shape)

    def initialize_from(self, value: torch.Tensor) -> None:
        """以张量范围初始化；per-channel 权重沿非通道维独立计算。"""

        detached = value.detach().float()
        with torch.no_grad():
            if self.channel_axis < 0:
                minimum, maximum = detached.amin(), detached.amax()
            else:
                dimensions = tuple(index for index in range(detached.ndim) if index != self.channel_axis)
                minimum, maximum = detached.amin(dim=dimensions), detached.amax(dim=dimensions)
            if self.symmetric:
                target_scale = torch.maximum(minimum.abs(), maximum.abs()) / max(self.qmax, 1)
                target_offset = torch.zeros_like(target_scale)
            else:
                target_scale = (maximum - minimum).clamp_min(1e-8) / max(self.qmax - self.qmin, 1)
                # beta 是反量化域 Offset；让 qmin 对齐观测最小值。
                target_offset = minimum - self.qmin * target_scale
            target_scale = target_scale.clamp_min(1e-8)
            self.log_scale.copy_(torch.log(torch.expm1(target_scale).clamp_min(1e-12)))
            self.offset.copy_(target_offset)
            self.initialized.fill_(True)

    def enable_observer(self, enabled: bool = True) -> None:
        self.observer_enabled.fill_(enabled)
        if enabled:
            self._samples.clear()
            self._observe_calls = 0

    def enable_fake_quant(self, enabled: bool = True) -> None:
        """独立控制 FakeQuant；Q0 必须关闭且不能影响 Observer。"""

        self.fake_quant_enabled.fill_(enabled)

    def _observe(self, value: torch.Tensor) -> None:
        if self.channel_axis >= 0:
            return
        flat = value.detach().float().flatten()
        # Keep a reservoir of observations, not simply the first tensors. The
        # former implementation filled 65k samples in the first four frames,
        # so later Camera/ISO buckets were invisible to Q0.
        maximum_chunks = 64
        samples_per_call = max(self.observer_max_samples // maximum_chunks, 1)
        if flat.numel() > samples_per_call:
            indices = torch.linspace(
                0, flat.numel() - 1, samples_per_call, device=flat.device
            ).long()
            flat = flat[indices]
        sample = flat.cpu()
        call_index = self._observe_calls
        self._observe_calls += 1
        if len(self._samples) < maximum_chunks:
            self._samples.append(sample)
            return
        # Deterministic reservoir sampling over observation calls.
        candidate = (1103515245 * (call_index + 1) + 12345) % (call_index + 1)
        if candidate < maximum_chunks:
            self._samples[int(candidate)] = sample

    @staticmethod
    def _balanced_bucket_mse(original: torch.Tensor, quantized: torch.Tensor) -> float:
        minimum, maximum = original.min(), original.max()
        if float(maximum - minimum) < 1e-12:
            return float(functional.mse_loss(quantized, original))
        normalized = (original - minimum) / (maximum - minimum)
        boundaries = (0.0, 0.02, 0.25, 0.75, 1.000001)
        scores = []
        for lower, upper in zip(boundaries, boundaries[1:]):
            mask = (normalized >= lower) & (normalized < upper)
            if bool(mask.any()):
                denominator = original[mask].square().mean().clamp_min(1e-8)
                scores.append(functional.mse_loss(quantized[mask], original[mask]) / denominator)
        return float(torch.stack(scores).mean()) if scores else 0.0

    def finalize_calibration(
        self,
        percentile_candidates: tuple[float, ...] = (99.9, 99.95, 99.99, 100.0),
    ) -> dict[str, float]:
        """用亮度桶等权 MSE 选择范围，避免暗部数量掩盖高光。"""

        if self.channel_axis >= 0:
            self.observer_enabled.fill_(False)
            return {"percentile": 100.0, "balanced_mse": 0.0, "saturation_rate": 0.0}
        if not self._samples:
            raise ValueError("量化器没有收集到校准样本")
        values = torch.cat(self._samples)
        best: tuple[float, float, float, float, float] | None = None
        for percentile in percentile_candidates:
            tail = max((100.0 - percentile) / 200.0, 0.0)
            minimum = torch.quantile(values, tail) if tail else values.min()
            maximum = torch.quantile(values, 1.0 - tail) if tail else values.max()
            scale = (maximum - minimum).clamp_min(1e-8) / max(self.qmax - self.qmin, 1)
            offset = torch.tensor(0.0) if self.symmetric else minimum - self.qmin * scale
            if self.symmetric:
                scale = torch.maximum(minimum.abs(), maximum.abs()) / max(self.qmax, 1)
            quantized = (torch.round((values - offset) / scale).clamp(self.qmin, self.qmax) * scale + offset)
            score = self._balanced_bucket_mse(values, quantized)
            q = (values - offset) / scale
            saturation = float(((q < self.qmin) | (q > self.qmax)).float().mean())
            candidate = (score, saturation, percentile, float(scale), float(offset))
            if best is None or candidate[:2] < best[:2]:
                best = candidate
        assert best is not None
        with torch.no_grad():
            # Keep 10% symmetric headroom around the observed interval. Mapping
            # extrema exactly to qmin/qmax makes a one-ULP Q1 scale update look
            # like saturation, while upstream Q/DQ can shift downstream tails.
            base_scale = torch.tensor(best[3], device=self.log_scale.device).clamp_min(1e-8)
            scale_tensor = base_scale * 1.10
            if self.symmetric:
                calibrated_offset = torch.zeros_like(self.offset)
            else:
                midpoint_q = (self.qmin + self.qmax) / 2.0
                center = torch.tensor(best[4], device=self.offset.device) + midpoint_q * base_scale
                calibrated_offset = center - midpoint_q * scale_tensor
            self.log_scale.copy_(torch.log(torch.expm1(scale_tensor).clamp_min(1e-12)))
            self.offset.copy_(calibrated_offset)
            self.initialized.fill_(True)
            self.observer_enabled.fill_(False)
            # A paired SimpleGate quantizer is exercised by both halves before
            # its joint observer range is finalized. Provisional overflow is
            # not a post-calibration result and must not poison the hard gate.
            self.last_saturation_rate.zero_()
            self.max_saturation_rate.zero_()
        self._samples.clear()
        return {
            "percentile": best[2],
            "balanced_mse": best[0],
            "saturation_rate": best[1],
            "range_headroom_fraction": 0.10,
        }

    def freeze_for_export(self) -> None:
        """把连续 Offset 吸收到可由 ONNX int8 Zero-point 表示的部署网格。"""

        with torch.no_grad():
            zero_point = torch.round(-self.offset / self.scale).clamp(self.qmin, self.qmax)
            if not self.symmetric:
                self.offset.copy_(-zero_point * self.scale)
            self.frozen_scale.copy_(self.scale)
            self.frozen_zero_point.copy_(zero_point.to(torch.int8))
            self.log_scale.requires_grad_(False)
            self.offset.requires_grad_(False)
            self.export_mode.fill_(True)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if torch.onnx.is_in_onnx_export():
            # Q/DQ 导出前必须调用 prepare_qdq_export；这里避免把状态判断追踪进静态图。
            return _QdqExportFunction.apply(value, self.frozen_scale, self.frozen_zero_point, self.channel_axis)
        if bool(self.observer_enabled):
            self._observe(value)
        if not bool(self.fake_quant_enabled):
            return value
        if not bool(self.initialized):
            self.initialize_from(value)
        if bool(self.export_mode):
            return _QdqExportFunction.apply(value, self.frozen_scale, self.frozen_zero_point, self.channel_axis)
        scale, offset = self._reshape(value)
        with torch.no_grad():
            normalized = (value.detach() - offset.detach()) / scale.detach().clamp_min(1e-8)
            saturation = ((normalized < self.qmin) | (normalized > self.qmax)).float().mean()
            self.last_saturation_rate.copy_(saturation)
            self.max_saturation_rate.copy_(torch.maximum(self.max_saturation_rate, saturation))
        element_count = (
            value.numel() // self.scale.numel()
            if self.channel_axis >= 0
            else value.numel()
        )
        factor = 1.0 / math.sqrt(max(element_count * self.qmax, 1))
        self.last_gradient_factor.copy_(torch.tensor(factor, device=value.device))
        self.gradient_element_count.copy_(
            torch.tensor(element_count, dtype=torch.int64, device=value.device)
        )
        scale = grad_scale(scale, factor)
        offset = grad_scale(offset, factor)
        quantized = round_ste((value - offset) / scale).clamp(self.qmin, self.qmax)
        return quantized * scale + offset

    def audit(self) -> dict[str, object]:
        scale = self.scale.detach().cpu().flatten()
        offset = (torch.zeros_like(self.offset) if self.symmetric else self.offset).detach().cpu().flatten()
        return {
            "bits": self.bits,
            "symmetric": self.symmetric,
            "per_channel": self.channel_axis >= 0,
            "channel_axis": self.channel_axis,
            "scale": float(scale[0]) if scale.numel() == 1 else scale.tolist(),
            "offset": float(offset[0]) if offset.numel() == 1 else offset.tolist(),
            "qmin": self.qmin,
            "qmax": self.qmax,
            "initialized": bool(self.initialized),
            "export_mode": bool(self.export_mode),
            "fake_quant_enabled": bool(self.fake_quant_enabled),
            "observer_enabled": bool(self.observer_enabled),
            "gradient_element_count": int(self.gradient_element_count),
            "gradient_factor": float(self.last_gradient_factor),
            "last_saturation_rate": float(self.last_saturation_rate),
            "max_saturation_rate": float(self.max_saturation_rate),
        }


class QatConv2d(nn.Module):
    """输入、权重和输出均显式 Fake Quant 的卷积。"""

    def __init__(self, conv: nn.Conv2d, activation_offset: bool) -> None:
        super().__init__()
        self.conv = copy.deepcopy(conv)
        self.input_quant = LearnableInt8FakeQuant(symmetric=not activation_offset, learnable_offset=activation_offset)
        self.weight_quant = LearnableInt8FakeQuant(symmetric=True, learnable_offset=False, channel_count=conv.out_channels)
        self.output_quant = LearnableInt8FakeQuant(symmetric=not activation_offset, learnable_offset=activation_offset)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.input_quant(value)
        weight = self.weight_quant(self.conv.weight)
        output = functional.conv2d(value, weight, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)
        return self.output_quant(output)


class QatLinear(nn.Module):
    """Condition Encoder 使用的可审计 Linear QAT 包装。"""

    def __init__(self, linear: nn.Linear, activation_offset: bool) -> None:
        super().__init__()
        self.linear = copy.deepcopy(linear)
        self.input_quant = LearnableInt8FakeQuant(symmetric=not activation_offset, learnable_offset=activation_offset)
        self.weight_quant = LearnableInt8FakeQuant(symmetric=True, learnable_offset=False, channel_count=linear.out_features)
        self.output_quant = LearnableInt8FakeQuant(symmetric=not activation_offset, learnable_offset=activation_offset)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.output_quant(functional.linear(self.input_quant(value), self.weight_quant(self.linear.weight), self.linear.bias))


@dataclass(frozen=True)
class QatPolicy:
    activation_offset: bool = True
    precision_mapping: str = "fixed_v7_0_mixed"
    weight_bits: int = 8
    activation_bits: int = 8
    residual_add_fp16: bool = True

    def __post_init__(self) -> None:
        if self.precision_mapping != "fixed_v7_0_mixed":
            raise ValueError("main 分支只允许 fixed_v7_0_mixed 精度映射")
        if self.weight_bits != 8 or self.activation_bits != 8:
            raise ValueError("INT8 区域固定为 W8A8")
        if not self.residual_add_fp16:
            raise ValueError("V7.0 Residual Add 必须保留 FP16")


def _replace_layers(parent: nn.Module, policy: QatPolicy, prefix: str = "") -> None:
    for name, child in list(parent.named_children()):
        path = f"{prefix}.{name}" if prefix else name
        protected_fp16 = path in ("intro", "ending") or path.startswith("condition_encoder")
        if protected_fp16:
            continue
        if isinstance(child, nn.Conv2d):
            setattr(parent, name, QatConv2d(child, policy.activation_offset))
        elif isinstance(child, nn.Linear):
            setattr(parent, name, QatLinear(child, policy.activation_offset))
        else:
            _replace_layers(child, policy, path)


def prepare_qat_model(model: nn.Module, policy: QatPolicy) -> nn.Module:
    """在模型副本上插入量化器，Dense/Pruned FP32 模型保持不变。"""

    qat_model = copy.deepcopy(model)
    _replace_layers(qat_model, policy)
    for module in qat_model.modules():
        if isinstance(module, StaticSimpleGate):
            shared_input_quant = LearnableInt8FakeQuant(
                symmetric=not policy.activation_offset, learnable_offset=policy.activation_offset
            )
            module.left_quant = shared_input_quant
            module.right_quant = shared_input_quant
            module.output_quant = LearnableInt8FakeQuant(symmetric=not policy.activation_offset, learnable_offset=policy.activation_offset)
        elif isinstance(module, LiteSCA):
            module.feature_quant = LearnableInt8FakeQuant(
                symmetric=not policy.activation_offset, learnable_offset=policy.activation_offset
            )
            module.scale_quant = LearnableInt8FakeQuant(
                symmetric=False, learnable_offset=True
            )
            module.output_quant = LearnableInt8FakeQuant(
                symmetric=not policy.activation_offset, learnable_offset=policy.activation_offset
            )
        elif isinstance(module, MobileNAFBlockDW) and not policy.residual_add_fp16:
            module.spatial_residual_quant = LearnableInt8FakeQuant(symmetric=not policy.activation_offset, learnable_offset=policy.activation_offset)
            module.channel_residual_quant = LearnableInt8FakeQuant(symmetric=not policy.activation_offset, learnable_offset=policy.activation_offset)
        elif isinstance(module, FiLMAffine) and module.dynamic_int8:
            module.feature_quant = LearnableInt8FakeQuant(symmetric=False, learnable_offset=True)
            module.gamma_quant = LearnableInt8FakeQuant(symmetric=False, learnable_offset=True)
            module.beta_quant = LearnableInt8FakeQuant(symmetric=False, learnable_offset=True)
            module.output_quant = LearnableInt8FakeQuant(symmetric=False, learnable_offset=True)
    return qat_model


def iter_quantizers(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, LearnableInt8FakeQuant):
            yield name, module


def calibrate_qat_model(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, dict[str, float]]:
    """Q0：完全旁路权重/激活 FakeQuant，只观察真正 FP 图的激活。"""

    quantizers = list(iter_quantizers(model))
    for _, quantizer in quantizers:
        quantizer.enable_fake_quant(False)
        quantizer.enable_observer(quantizer.channel_axis < 0)
    training = model.training
    model.eval()
    with torch.no_grad():
        for image, condition in batches:
            model(image, condition)
    model.train(training)
    report: dict[str, dict[str, float | bool | str]] = {}
    for name, quantizer in quantizers:
        if quantizer.channel_axis < 0:
            report[name] = {
                **quantizer.finalize_calibration(),
                "q0_fake_quant_bypassed": True,
                "calibration_source": "fp_activation",
            }
    for module in model.modules():
        if isinstance(module, QatConv2d):
            module.weight_quant.initialize_from(module.conv.weight)
        elif isinstance(module, QatLinear):
            module.weight_quant.initialize_from(module.linear.weight)
    for _, quantizer in quantizers:
        quantizer.enable_observer(False)
        quantizer.enable_fake_quant(True)
    return report


def configure_qat_phase(model: nn.Module, phase: str) -> None:
    """Q1仅量化参数、Q2联合训练、Q3固定量化网格。"""

    if phase not in ("q1", "q2", "q3"):
        raise ValueError("QAT Phase 只允许 q1/q2/q3")
    quantizer_parameters = {id(parameter) for _, quantizer in iter_quantizers(model) for parameter in quantizer.parameters()}
    for parameter in model.parameters():
        is_quantizer = id(parameter) in quantizer_parameters
        parameter.requires_grad_(is_quantizer if phase == "q1" else not (phase == "q3" and is_quantizer))


def prepare_qdq_export(model: nn.Module) -> dict[str, dict[str, object]]:
    """冻结全部量化器并返回逐层 Quant Policy 审计。"""

    report = {}
    for name, quantizer in iter_quantizers(model):
        quantizer.freeze_for_export()
        report[name] = quantizer.audit()
    return report


def audit_qat_model(model: nn.Module) -> dict[str, dict[str, object]]:
    return {name: quantizer.audit() for name, quantizer in iter_quantizers(model)}


def audit_lite_sca_quantization(model: nn.Module) -> dict[str, object]:
    """确认八个 V7.0 Lite-SCA 均具有显式 W8A8 Scale/Multiply 量化边界。"""

    modules: dict[str, dict[str, object]] = {}
    for name, module in model.named_modules():
        if not isinstance(module, LiteSCA):
            continue
        modules[name] = {
            "channels": module.channels,
            "channel_conv": module.channel_conv.__class__.__name__,
            "feature_quant": module.feature_quant.__class__.__name__,
            "scale_quant": module.scale_quant.__class__.__name__,
            "output_quant": module.output_quant.__class__.__name__,
            "int32_multiply_reference": True,
            "target_fusion_pending": True,
        }
    return {
        "lite_sca_count": len(modules),
        "all_quantized": bool(modules) and all(
            item["channel_conv"] == "QatConv2d"
            and item["feature_quant"] == "LearnableInt8FakeQuant"
            and item["scale_quant"] == "LearnableInt8FakeQuant"
            and item["output_quant"] == "LearnableInt8FakeQuant"
            for item in modules.values()
        ),
        "target_fusion_pending": True,
        "modules": modules,
    }


class _StreamingErrorMetrics:
    """FiLM 大 Tensor 的有界内存误差统计与确定性 P99 Reservoir。"""

    def __init__(self, reservoir_size: int = 65536) -> None:
        self.count = 0
        self.sum_abs = 0.0
        self.sum_square_error = 0.0
        self.sum_square_reference = 0.0
        self.max_abs = 0.0
        self.nan_inf = 0
        self.reservoir_size = reservoir_size
        self.reservoir: list[torch.Tensor] = []

    def update(self, reference: torch.Tensor, candidate: torch.Tensor) -> None:
        reference = reference.detach().float()
        candidate = candidate.detach().float()
        finite = torch.isfinite(reference) & torch.isfinite(candidate)
        self.nan_inf += int((~finite).sum())
        if not bool(finite.any()):
            return
        reference = reference[finite]
        error = (reference - candidate[finite]).abs()
        self.count += error.numel()
        self.sum_abs += float(error.sum())
        self.sum_square_error += float(error.square().sum())
        self.sum_square_reference += float(reference.square().sum())
        self.max_abs = max(self.max_abs, float(error.max()))
        remaining = self.reservoir_size - sum(item.numel() for item in self.reservoir)
        if remaining > 0:
            if error.numel() > remaining:
                index = torch.linspace(0, error.numel() - 1, remaining, device=error.device).long()
                error = error[index]
            self.reservoir.append(error.cpu())

    def report(self) -> dict[str, float | int]:
        if self.count == 0:
            return {"count": 0, "mae": 0.0, "rmse": 0.0, "p99_abs_error": 0.0,
                    "max_abs_error": 0.0, "sqnr_db": 0.0, "nan_inf_count": self.nan_inf}
        samples = torch.cat(self.reservoir) if self.reservoir else torch.zeros(1)
        return {
            "count": self.count,
            "mae": self.sum_abs / self.count,
            "rmse": math.sqrt(self.sum_square_error / self.count),
            "p99_abs_error": float(torch.quantile(samples, 0.99)),
            "max_abs_error": self.max_abs,
            "sqnr_db": 10.0 * math.log10(
                max(self.sum_square_reference, 1e-20) / max(self.sum_square_error, 1e-20)
            ),
            "nan_inf_count": self.nan_inf,
        }


def _quant_spec(quantizer: LearnableInt8FakeQuant):
    from .dynamic_affine import QuantTensorSpec

    scale = float(quantizer.scale.detach().flatten()[0])
    offset = torch.zeros_like(quantizer.offset) if quantizer.symmetric else quantizer.offset.detach()
    zero_point = int(torch.round(-offset.flatten()[0] / scale).clamp(-128, 127))
    return QuantTensorSpec(scale=scale, zero_point=zero_point, qmin=-128, qmax=127)


def _fake_quant_with_spec(value: torch.Tensor, spec) -> torch.Tensor:
    """以部署 INT8 Scale/Zero-point 生成与整数参考同网格的浮点 FakeQuant。"""

    quantized = torch.round(value / spec.scale + spec.zero_point).clamp(
        spec.qmin, spec.qmax
    )
    return (quantized - spec.zero_point) * spec.scale


def audit_film_quantization(
    fp32_model: nn.Module,
    qat_model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, object]:
    """直接审计 Stage3/Middle FP、FakeQuant 与整数 Dynamic Affine 三路径。"""

    from .dynamic_affine import integer_dynamic_affine_reference

    if not hasattr(qat_model, "film_stage3") or not hasattr(qat_model, "film_middle"):
        raise ValueError("FiLM 审计要求模型包含 Stage3/Middle FiLM")
    if batches is None:
        image = torch.zeros(2, 4, 16, 16)
        condition = torch.full((2, 24), 0.5)
        condition[:, 10:22] = 0.0
        condition[0, (10, 14, 18)] = 1.0
        condition[1, (12, 15, 20)] = 1.0
        condition[:, 22:24] = 1.0
        batches = [(image, condition)]

    metrics: dict[tuple[str, str, str, str], _StreamingErrorMetrics] = {}
    saturation: dict[tuple[str, str, str], list[float]] = {}
    accumulator_abs_max: dict[tuple[str, str], int] = {}
    overflow: dict[tuple[str, str], bool] = {}
    sample_count = {"stage3": {"main": 0, "tele": 0}, "middle": {"main": 0, "tele": 0}}
    current_condition: torch.Tensor | None = None

    def update_metric(stage: str, camera: str, tensor_name: str, comparison: str,
                      reference: torch.Tensor, candidate: torch.Tensor) -> None:
        key = (stage, camera, tensor_name, comparison)
        metrics.setdefault(key, _StreamingErrorMetrics()).update(reference, candidate)

    def audit_hook(stage: str):
        def hook(module: FiLMAffine, inputs: tuple[torch.Tensor, torch.Tensor]) -> None:
            feature, parameters = inputs
            gamma = 1.0 + 0.1 * functional.hardtanh(
                parameters[:, : module.channels, None, None], -1.0, 1.0
            )
            beta = 0.1 * functional.hardtanh(
                parameters[:, module.channels :, None, None], -1.0, 1.0
            )
            fp_output = feature * gamma + beta
            feature_spec = _quant_spec(module.feature_quant)
            gamma_spec = _quant_spec(module.gamma_quant)
            beta_spec = _quant_spec(module.beta_quant)
            output_spec = _quant_spec(module.output_quant)
            fake_feature = _fake_quant_with_spec(feature, feature_spec)
            fake_gamma = _fake_quant_with_spec(gamma, gamma_spec)
            fake_beta = _fake_quant_with_spec(beta, beta_spec)
            fake_output = _fake_quant_with_spec(
                fake_feature * fake_gamma + fake_beta, output_spec
            )
            integer_output, integer_audit = integer_dynamic_affine_reference(
                feature, gamma, beta,
                feature_spec, gamma_spec, beta_spec, output_spec,
            )
            assert current_condition is not None
            for index in range(feature.shape[0]):
                camera = "tele" if float(current_condition[index, 12]) > float(current_condition[index, 10]) else "main"
                sample_count[stage][camera] += 1
                tensors = {
                    "feature": (feature[index], fake_feature[index]),
                    "gamma": (gamma[index], fake_gamma[index]),
                    "beta": (beta[index], fake_beta[index]),
                    "output": (fp_output[index], fake_output[index]),
                }
                for name, (fp_value, fake_value) in tensors.items():
                    update_metric(stage, camera, name, "fp_vs_fakequant", fp_value, fake_value)
                update_metric(stage, camera, "output", "fakequant_vs_integer",
                              fake_output[index], integer_output[index])
                update_metric(stage, camera, "output", "fp_vs_integer",
                              fp_output[index], integer_output[index])
                accumulator_abs_max[(stage, camera)] = max(
                    accumulator_abs_max.get((stage, camera), 0),
                    int(integer_audit["int32_abs_max"]),
                )
                overflow[(stage, camera)] = overflow.get((stage, camera), False) or bool(
                    integer_audit["int32_overflow"]
                )
                for name, value, quantizer in (
                    ("feature", feature[index : index + 1], module.feature_quant),
                    ("gamma", gamma[index : index + 1], module.gamma_quant),
                    ("beta", beta[index : index + 1], module.beta_quant),
                    ("output", fp_output[index : index + 1], module.output_quant),
                ):
                    scale, offset = quantizer._reshape(value)
                    normalized = (value - offset) / scale
                    rate = float(((normalized < -128) | (normalized > 127)).float().mean())
                    saturation.setdefault((stage, camera, name), []).append(rate)
        return hook

    hooks = [
        qat_model.film_stage3.register_forward_pre_hook(audit_hook("stage3")),
        qat_model.film_middle.register_forward_pre_hook(audit_hook("middle")),
    ]
    training = qat_model.training
    qat_model.eval()
    device = next(qat_model.parameters()).device
    try:
        with torch.no_grad():
            for image, condition in batches:
                current_condition = condition.to(device).float()
                qat_model(image.to(device).float(), current_condition)
    finally:
        for handle in hooks:
            handle.remove()
        qat_model.train(training)

    stages: dict[str, object] = {}
    all_passed = True
    for stage, module in (("stage3", qat_model.film_stage3), ("middle", qat_model.film_middle)):
        stage_report: dict[str, object] = {}
        output_scale = float(module.output_quant.scale.detach().flatten()[0])
        for camera in ("main", "tele"):
            camera_metrics = {
                f"{name}.{comparison}": value.report()
                for (metric_stage, metric_camera, name, comparison), value in metrics.items()
                if metric_stage == stage and metric_camera == camera
            }
            fq_integer = camera_metrics.get("output.fakequant_vs_integer", {})
            camera_passed = (
                sample_count[stage][camera] > 0
                and float(fq_integer.get("max_abs_error", float("inf"))) <= output_scale + 1e-12
                and all(float(sum(values) / len(values)) < 0.001
                        for (s, c, _), values in saturation.items() if s == stage and c == camera)
                and all(int(item["nan_inf_count"]) == 0 for item in camera_metrics.values())
                and not overflow.get((stage, camera), False)
            )
            all_passed = all_passed and camera_passed
            stage_report[camera] = {
                "sample_count": sample_count[stage][camera],
                "metrics": camera_metrics,
                "saturation_rate": {
                    name: sum(values) / len(values)
                    for (s, c, name), values in saturation.items() if s == stage and c == camera
                },
                "output_scale": output_scale,
                "int32_abs_max": accumulator_abs_max.get((stage, camera), 0),
                "int32_overflow": overflow.get((stage, camera), False),
                "passed": camera_passed,
            }
        stages[stage] = stage_report

    with torch.no_grad():
        health_condition = torch.full((2, 24), 0.5, device=device)
        health_condition[:, 10:22] = 0.0
        health_condition[0, (10, 14, 18)] = 1.0
        health_condition[1, (12, 15, 20)] = 1.0
        heads = qat_model.condition_encoder(health_condition)
    return {
        "audit_semantics": "stage3_middle_fp_fakequant_integer_three_path",
        "condition_encoder_health": {
            "head_shapes": [list(value.shape) for value in heads],
            "finite": all(bool(torch.isfinite(value).all()) for value in heads),
            "protected_fp16_only": True,
        },
        "stages": stages,
        "all_passed": all_passed,
        "dynamic_affine_target_pending": True,
    }


@dataclass(frozen=True)
class OffsetMicrobenchmarkResult:
    compile_succeeded: bool
    npu_only: bool
    fusion_preserved: bool
    symmetric_p95_ms: float
    asymmetric_p95_ms: float

    def __post_init__(self) -> None:
        if self.compile_succeeded and (self.symmetric_p95_ms <= 0.0 or self.asymmetric_p95_ms <= 0.0):
            raise ValueError("Offset微基准P95必须为正数")

    def allow_learnable_offset(self) -> bool:
        if not (self.compile_succeeded and self.npu_only and self.fusion_preserved):
            return False
        regression = self.asymmetric_p95_ms - self.symmetric_p95_ms
        return regression <= min(0.1, self.symmetric_p95_ms * 0.03)


@dataclass(frozen=True)
class FilmPrecisionGateResult:
    """FiLM FP16 候选必须先由画质触发，再同时通过部署门禁。"""

    psnr_drop_db: float
    critical_saturation_rate: float
    camera_bucket_abnormal: bool
    fp16_compiled: bool
    fp16_npu_only: bool
    fp16_p95_ms: float

    def __post_init__(self) -> None:
        if self.psnr_drop_db < 0.0 or not 0.0 <= self.critical_saturation_rate <= 1.0:
            raise ValueError("FiLM画质门禁指标范围非法")
        if self.fp16_compiled and self.fp16_p95_ms <= 0.0:
            raise ValueError("FiLM FP16 P95必须为正数")

    def quality_triggered(self) -> bool:
        return should_enable_film_fp16(
            self.psnr_drop_db,
            self.critical_saturation_rate,
            self.camera_bucket_abnormal,
        )

    def select_fp16_npu_island(self) -> bool:
        return (
            self.quality_triggered()
            and self.fp16_compiled
            and self.fp16_npu_only
            and self.fp16_p95_ms <= 8.0
        )


def should_enable_film_fp16(
    psnr_drop_db: float,
    critical_saturation_rate: float,
    camera_bucket_abnormal: bool,
) -> bool:
    """FiLM FP16 只由画质证据触发，最终仍需 NPU/时延门禁。"""

    return psnr_drop_db > 0.03 or critical_saturation_rate > 0.01 or camera_bucket_abnormal
