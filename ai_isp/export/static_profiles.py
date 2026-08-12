"""V7.0 单一 RYYB 4:3 混合精度 ONNX 导出、图审计与数值对齐。"""

from __future__ import annotations

import copy
from collections import Counter
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import onnx
import onnxruntime
import torch
from torch import nn

from ai_isp.models.mobile_nafnet import LiteSCA, MobileNAFNetW16
from ai_isp.models.static_simple_gate import StaticSimpleGate
from ai_isp.runtime.profiles import FIXED_RYYB_PROFILE


ALLOWED_ONNX_OPS = {
    "Add", "AveragePool", "Cast", "Clip", "Concat", "Constant", "Conv", "DequantizeLinear",
    "Expand", "Gather", "Gemm", "Identity", "MatMul", "Mul", "QuantizeLinear",
    "GlobalAveragePool", "HardSigmoid", "ReduceMean", "Relu", "Reshape", "Resize", "Shape",
    "Slice", "Transpose", "Unsqueeze",
}
FORBIDDEN_DYNAMIC_GATE_OPS = {"Split", "SplitToSequence"}
SMOKE_SHAPE = (32, 48)


class _MixedPrecisionBoundary(nn.Module):
    """Freeze the public OM boundary to FP16 even when fake-quant math promotes internally."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, packed_raw: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.model(packed_raw, condition).to(dtype=packed_raw.dtype)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_legacy_simple_gates(
    model: nn.Module,
    channel_map: dict[str, int] | None = None,
) -> tuple[nn.Module, list[dict[str, object]]]:
    """只在模型副本上显式替换遗留 SimpleGate，绝不修改类或全局 forward。"""

    deploy = copy.deepcopy(model)
    replacements: list[dict[str, object]] = []
    channel_map = channel_map or {}

    def visit(parent: nn.Module, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if child.__class__.__name__ == "SimpleGate":
                channels = channel_map.get(path)
                if channels is None:
                    for attribute in ("channels", "channel", "dim"):
                        value = getattr(child, attribute, None)
                        if isinstance(value, int):
                            channels = value
                            break
                if channels is None or channels <= 0:
                    raise ValueError(f"遗留 SimpleGate {path} 无法推断静态半通道；请提供 channel_map")
                setattr(parent, name, StaticSimpleGate(channels))
                replacements.append({"name": path, "channels": channels})
            else:
                visit(child, path)

    visit(deploy)
    return deploy, replacements


def prepare_export_model(
    model: nn.Module,
    allow_legacy_replacement: bool = False,
    legacy_gate_channels: dict[str, int] | None = None,
) -> tuple[nn.Module, dict[str, object]]:
    """在副本上检查静态 Gate；当前发布模型禁止全局 Monkey Patch。"""

    if allow_legacy_replacement:
        deploy, replacements = replace_legacy_simple_gates(model, legacy_gate_channels)
    else:
        deploy, replacements = copy.deepcopy(model), []
    deploy = deploy.eval().cpu()
    gates = []
    lite_sca = []
    for name, module in deploy.named_modules():
        if isinstance(module, StaticSimpleGate):
            if module.channels <= 0 or module.channels % 16:
                raise ValueError(f"StaticSimpleGate {name} 通道未按 16 对齐")
            gates.append({"name": name, "channels": module.channels})
        elif module.__class__.__name__ == "SimpleGate":
            raise ValueError(f"检测到遗留动态 SimpleGate {name}；必须在模型副本上受控转换")
        if isinstance(module, LiteSCA):
            channel_conv = getattr(module.channel_conv, "conv", module.channel_conv)
            if (
                module.channels <= 0
                or module.channels % 16
                or channel_conv.in_channels != module.channels
                or channel_conv.out_channels != module.channels
            ):
                raise ValueError(f"Lite-SCA {name} 未保持 C×C 16 对齐拓扑")
            lite_sca.append({"name": name, "channels": module.channels})
    if not gates:
        raise ValueError("部署模型没有 StaticSimpleGate，疑似导出了错误拓扑")
    if isinstance(deploy, MobileNAFNetW16) and len(lite_sca) != 8:
        raise ValueError(f"V7.0 部署模型必须恰好包含8个 Lite-SCA，收到 {len(lite_sca)}")
    if lite_sca and not all(item["name"].startswith(("encoders.2.", "middle.")) for item in lite_sca):
        raise ValueError("Lite-SCA 只能位于 Encoder Stage3 和 Middle")
    return deploy, {
        "global_monkey_patch": False,
        "static_gates": gates,
        "lite_sca": lite_sca,
        "legacy_replacements": replacements,
    }


def inspect_onnx(path: str | Path) -> dict[str, object]:
    """审计固定 Shape、动态 Slice、Gate 风险算子和部署白名单。"""

    path = Path(path)
    graph = onnx.load(path)
    operators = sorted({node.op_type for node in graph.graph.node})
    operator_counts = dict(sorted(Counter(node.op_type for node in graph.graph.node).items()))
    unsupported = sorted(set(operators) - ALLOWED_ONNX_OPS)
    forbidden = sorted(set(operators) & FORBIDDEN_DYNAMIC_GATE_OPS)
    producer_by_output = {output: node.op_type for node in graph.graph.node for output in node.output}
    initializers = {item.name for item in graph.graph.initializer}
    dynamic_slice_inputs: list[str] = []
    for node in graph.graph.node:
        if node.op_type != "Slice":
            continue
        for name in node.input[1:]:
            if name and name not in initializers and producer_by_output.get(name) != "Constant":
                dynamic_slice_inputs.append(name)
    input_shapes = {
        item.name: [dimension.dim_value for dimension in item.type.tensor_type.shape.dim]
        for item in graph.graph.input
    }
    condition_cast_count = sum(
        1 for node in graph.graph.node if node.op_type == "Cast" and node.input and node.input[0] == "condition"
    )
    input_element_types = {
        item.name: int(item.type.tensor_type.elem_type)
        for item in graph.graph.input
    }
    output_element_types = {
        item.name: int(item.type.tensor_type.elem_type)
        for item in graph.graph.output
    }
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "operators": operators,
        "operator_counts": operator_counts,
        "unsupported_operators": unsupported,
        "forbidden_gate_operators": forbidden,
        "dynamic_slice_inputs": sorted(set(dynamic_slice_inputs)),
        "input_shapes": input_shapes,
        "input_element_types": input_element_types,
        "output_element_types": output_element_types,
        "condition_cast_count": condition_cast_count,
    }


def _valid_main_condition() -> torch.Tensor:
    condition = torch.zeros(1, 24, dtype=torch.float32)
    condition[:, :10] = 0.5
    condition[:, 10] = 1.0
    condition[:, 14] = 1.0
    condition[:, 18] = 1.0
    condition[:, 22] = 1.0
    condition[:, 23] = 1.0
    return condition


def _export_one(
    model: nn.Module,
    path: Path,
    height: int,
    width: int,
    mixed_precision_boundary: bool = False,
) -> dict[str, object]:
    torch.manual_seed(20260804)
    image = torch.rand(1, 4, height, width, dtype=torch.float32)
    condition = _valid_main_condition()
    deploy, gate_report = prepare_export_model(model)
    if mixed_precision_boundary:
        deploy = deploy.half()
        deploy = _MixedPrecisionBoundary(deploy)
        image = image.half()
    with torch.no_grad():
        torch_output = deploy(image, condition).cpu().numpy()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"torch(\.|$)")
        warnings.filterwarnings("ignore", category=DeprecationWarning, message="You are using the legacy.*")
        torch.onnx.export(
            deploy,
            (image, condition),
            str(path),
            input_names=("packed_raw", "condition"),
            output_names=("noise_pred",),
            opset_version=19,
            do_constant_folding=True,
            dynamo=False,
        )
    if mixed_precision_boundary:
        finite_alignment = False
        alignment = {
            "available": False,
            "max_abs_error": None,
            "mean_abs_error": None,
            "reason": "CPU ONNX Runtime 不作为 FP16 Q/DQ 部署图数值证据；使用独立 FP32 Q/DQ Reference 并等待目标端",
        }
    else:
        session = onnxruntime.InferenceSession(str(path), providers=("CPUExecutionProvider",))
        ort_output = session.run(None, {"packed_raw": image.numpy(), "condition": condition.numpy()})[0]
        finite_alignment = bool(np.isfinite(torch_output).all() and np.isfinite(ort_output).all())
        alignment = {
            "available": finite_alignment,
            "max_abs_error": float(np.max(np.abs(torch_output - ort_output))) if finite_alignment else None,
            "mean_abs_error": float(np.mean(np.abs(torch_output - ort_output))) if finite_alignment else None,
            "reason": "" if finite_alignment else "PyTorch/ONNX Runtime 数值包含 NaN/Inf",
        }
    audit = inspect_onnx(path)
    if audit["unsupported_operators"]:
        raise ValueError(f"ONNX 出现非白名单算子: {audit['unsupported_operators']}")
    if audit["forbidden_gate_operators"] or audit["dynamic_slice_inputs"]:
        raise ValueError("ONNX 含动态 Gate/Slice，禁止进入 ATC")
    expected_lite_sca = len(gate_report["lite_sca"])
    if expected_lite_sca and (
        audit["operator_counts"].get("GlobalAveragePool", 0) != expected_lite_sca
        or audit["operator_counts"].get("HardSigmoid", 0) != expected_lite_sca
    ):
        raise ValueError("ONNX Lite-SCA GAP/HardSigmoid 数量与冻结拓扑不一致")
    if mixed_precision_boundary and audit["condition_cast_count"] != 1:
        raise ValueError(f"Condition FP32→FP16 Cast 必须恰好一次: {audit['condition_cast_count']}")
    if mixed_precision_boundary:
        if audit["input_element_types"].get("packed_raw") != onnx.TensorProto.FLOAT16:
            raise ValueError("Mixed ONNX packed_raw 必须为 FP16")
        if audit["input_element_types"].get("condition") != onnx.TensorProto.FLOAT:
            raise ValueError("Mixed ONNX condition 必须为 FP32")
        if audit["output_element_types"].get("noise_pred") != onnx.TensorProto.FLOAT16:
            raise ValueError("Mixed ONNX noise_pred 必须为 FP16")
    tolerance = 1e-3 if mixed_precision_boundary else 1e-4
    if not finite_alignment and not mixed_precision_boundary:
        raise ValueError("PyTorch→ONNX 数值包含 NaN/Inf")
    if finite_alignment and alignment["max_abs_error"] > tolerance:
        raise ValueError(f"PyTorch→ONNX 最大误差超限: {alignment['max_abs_error']}")
    return {
        **audit,
        "alignment": alignment,
        "gate_export": gate_report,
        "mixed_precision_boundary": mixed_precision_boundary,
    }


def export_fixed_model(
    model: nn.Module,
    output_dir: str | Path,
    profile_mode: str = "smoke",
    mixed_precision_boundary: bool = False,
    filename: str = "dark_preview_ryyb_4x3.onnx",
) -> dict[str, dict[str, object]]:
    """只导出一个 RYYB_4X3 ONNX；release 模式使用固定发布 Shape。"""

    if profile_mode not in ("smoke", "release"):
        raise ValueError("profile_mode 必须为 smoke 或 release")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    profile = FIXED_RYYB_PROFILE
    height, width = SMOKE_SHAPE if profile_mode == "smoke" else (profile.compile_height, profile.compile_width)
    path = output_dir / filename
    report = {
        profile.profile_id: {
            "profile_mode": profile_mode,
            "compile_height": height,
            "compile_width": width,
            "release_compile_height": profile.compile_height,
            "release_compile_width": profile.compile_width,
            "raw_height": profile.raw_height,
            "raw_width": profile.raw_width,
            **_export_one(model, path, height, width, mixed_precision_boundary),
        }
    }
    (output_dir / "onnx_export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def export_static_profiles(model: nn.Module, output_dir: str | Path, profile_mode: str = "smoke"):
    """导出 V7.0 冻结的单一静态 Shape。"""

    return export_fixed_model(model, output_dir, profile_mode)
