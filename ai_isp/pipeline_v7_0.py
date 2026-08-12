"""V7.0 完整开发流水线：训练→固定拓扑→Q0/Q1→Q2/Q3→制品闭锁。"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import onnxruntime
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader
import yaml

from ai_isp.data.ryyb_contract import RYYB_CFA_OFFSETS, validate_release_dataset_requirements
from ai_isp.data.ryyb_dataset import BalancedCameraSampler, RyybRawPatchDataset
from ai_isp.data.sidd_dataset import SiddRawPatchDataset
from ai_isp.export.freeze_topology import freeze_topology
from ai_isp.export.om_release import (
    OmCompileConfig,
    build_v7_engineering_manifest,
    compile_single_om,
    sha256_file,
)
from ai_isp.export.static_profiles import export_fixed_model
from ai_isp.losses.dark_preview_losses import fixed_reference_isp, global_ssim, raw_psnr
from ai_isp.models import (
    ConditionalNAFNetW32Teacher,
    FiLMAffine,
    V7_FIXED_FEATURE_CHANNELS,
    V7_FIXED_TOPOLOGY_ID,
    build_mobile_nafnet_w16,
)
from ai_isp.pruning import StructuredMobileNAFPruner, estimate_macs_at_shape
from ai_isp.qat_training import QatTrainingConfig, train_qat
from ai_isp.quantization import (
    QatPolicy,
    audit_lite_sca_quantization,
    iter_quantizers,
    prepare_qdq_export,
)
from ai_isp.runtime import DmaBufFrame, DmaBufPoolContract
from ai_isp.training_stages import TrainingStageConfig, train_distillation_stage, train_supervised_stage


@dataclass(frozen=True)
class V70PipelineConfig:
    output_dir: str
    dataset_root: str = "datasets/SIDD_Training_Subset"
    ryyb_manifest: str | None = None
    patch_size: int = 32
    max_pairs: int = 2
    samples_per_epoch: int = 8
    patch_batch_size: int = 1
    full_batch_size: int = 1
    calibration_batch_size: int = 1
    teacher_steps: int = 1
    student_steps: int = 1
    kd_steps: int = 1
    pruning_recovery_steps: int = 1
    pruning_recovery_max_steps: int = 1
    phase1_steps: int = 1
    calibration_frames: int = 1
    q1_steps: int = 1
    q2_steps: int = 1
    q3_steps: int = 1
    device: str = "cpu"
    seed: int = 20260812
    export_mode: str = "smoke"
    soc_version: str = "Kirin9000_TARGET_DDK_REQUIRED"
    student_activation_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.export_mode not in ("smoke", "release"):
            raise ValueError("export_mode 只允许 smoke/release")
        if self.export_mode == "release":
            if (
                self.patch_batch_size != 8
                or self.full_batch_size != 1
                or self.calibration_batch_size != 1
            ):
                raise ValueError("V7.0 量产 Batch 必须为 Patch=8(4+4)、Full=1、Calibration=1")
            if self.calibration_frames < 4096 or self.calibration_frames % 2:
                raise ValueError("V7.0 量产 Q0 至少4096帧且 Main/Tele 等量")
            if self.pruning_recovery_steps != 160000 or self.pruning_recovery_max_steps != 220000:
                raise ValueError("V7.0 P0 恢复必须为160k，最大220k")
            if self.phase1_steps != 10000 or self.q1_steps != 2000:
                raise ValueError("V7.0 必须执行 P1=10k、Q1=2k")
            if not 50000 <= self.q2_steps <= 80000 or self.q3_steps != 10000:
                raise ValueError("V7.0 固定拓扑必须执行 Q2=50k~80k、Q3=10k")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "V70PipelineConfig":
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))

def _loader(
    config: V70PipelineConfig,
    full_size: bool = False,
    calibration: bool = False,
):
    if full_size and calibration:
        raise ValueError("Loader 不能同时为 full_size 和 calibration")
    batch_size = (
        config.full_batch_size
        if full_size
        else config.calibration_batch_size
        if calibration
        else config.patch_batch_size
    )
    if config.ryyb_manifest:
        patch_size: int | tuple[int, int] = (768, 1024) if full_size else config.patch_size
        dataset = RyybRawPatchDataset(
            config.ryyb_manifest,
            split="train",
            patch_size=patch_size,
            samples_per_epoch=config.samples_per_epoch,
            seed=config.seed,
            deterministic=(config.export_mode == "smoke"),
        )
        if config.export_mode == "release":
            validate_release_dataset_requirements(dataset.records)
            if config.patch_batch_size != 8:
                raise ValueError("V7.0 量产 Patch 逻辑 Batch 必须为 4 Main + 4 Tele")
            if config.full_batch_size != 1 or config.calibration_batch_size != 1:
                raise ValueError("V7.0 全尺寸与 Q0 校准 Batch 必须为1")
            if config.calibration_frames < 4096 or config.calibration_frames % 2:
                raise ValueError("量产 Q0 校准帧不少于4096且 Main/Tele 等量")
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=BalancedCameraSampler(dataset, config.seed),
            num_workers=0,
        ), False
    # SIDD 只用于 CPU 工程冒烟；full_size 标志不会伪造发布全尺寸数据。
    dataset = SiddRawPatchDataset(
        config.dataset_root,
        patch_size=config.patch_size,
        samples_per_epoch=config.samples_per_epoch,
        seed=config.seed,
        max_pairs=config.max_pairs,
        deterministic=True,
        augment=True,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0), True


def _stage_config(
    config: V70PipelineConfig,
    name: str,
    steps: int,
    learning_rate: float,
    base_dir: Path | None = None,
) -> TrainingStageConfig:
    return TrainingStageConfig(
        stage_name=name,
        output_dir=str((base_dir or (Path(config.output_dir) / "training")) / name),
        steps=steps,
        learning_rate=learning_rate,
        accumulation_steps=1 if config.device == "cpu" else 16,
        warmup_steps=0 if steps < 10 else min(5000, steps // 10),
        checkpoint_interval=0 if steps < 10 else 1000,
        device=config.device,
        seed=config.seed,
        student_activation_checkpointing=(
            config.student_activation_checkpointing and name != "teacher_fp32"
        ),
    )


def _first_inputs(loader) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = next(iter(loader))
    return batch["noisy"].float(), batch["clean"].float(), batch["condition"].float()


def _calibration_batches(loader, frame_count: int, force_balanced_camera: bool = False):
    iterator = iter(loader)
    for _ in range(frame_count):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        condition = batch["condition"].float()
        if force_balanced_camera:
            condition = _camera_condition(condition, "main" if _ % 2 == 0 else "tele")
        yield batch["noisy"].float(), condition


def _activation_saturation_probe(
    model: nn.Module,
    loader,
    frame_count: int,
    force_balanced_camera: bool,
) -> dict[str, object]:
    """Measure the hard gate after Q1, excluding provisional training forwards and weights."""

    quantizers = list(iter_quantizers(model))
    for _, quantizer in quantizers:
        quantizer.last_saturation_rate.zero_()
        quantizer.max_saturation_rate.zero_()
    model.eval()
    with torch.no_grad():
        for image, condition in _calibration_batches(loader, frame_count, force_balanced_camera):
            model(image, condition)
    layers = {
        name: float(quantizer.max_saturation_rate)
        for name, quantizer in quantizers
        if quantizer.channel_axis < 0
    }
    return {
        "definition": "quantization_pre_range_overflow / activation_elements",
        "frames": frame_count,
        "camera_balanced": True,
        "excludes_per_channel_weights": True,
        "layers": layers,
        "maximum": max(layers.values(), default=0.0),
    }


def _tune_activation_ranges(
    model: nn.Module,
    loader,
    frame_count: int,
    force_balanced_camera: bool,
) -> dict[str, object]:
    """Expand only failing activation ranges; never relax the 0.1% gate."""

    history = []
    quantizers = dict(iter_quantizers(model))
    for iteration in range(9):
        probe = _activation_saturation_probe(
            model, loader, frame_count, force_balanced_camera
        )
        history.append({"iteration": iteration, "maximum": probe["maximum"]})
        failing = {
            name for name, rate in probe["layers"].items() if float(rate) >= 0.001
        }
        if not failing:
            return {**probe, "range_tuning_history": history, "passed": True}
        with torch.no_grad():
            for name in failing:
                quantizer = quantizers[name]
                old_scale = quantizer.scale.detach()
                new_scale = old_scale * 1.05
                if not quantizer.symmetric:
                    midpoint_q = (quantizer.qmin + quantizer.qmax) / 2.0
                    center = quantizer.offset.detach() + midpoint_q * old_scale
                    quantizer.offset.copy_(center - midpoint_q * new_scale)
                quantizer.log_scale.copy_(
                    torch.log(torch.expm1(new_scale).clamp_min(1e-12))
                )
    return {**probe, "range_tuning_history": history, "passed": False}


def _activation_peak_at_release_shape(
    model: nn.Module, image: torch.Tensor, condition: torch.Tensor
) -> int:
    source_height, source_width = image.shape[-2:]
    ratio = (768 // source_height) * (1024 // source_width)
    peaks = []
    hooks = []

    def record(_module, _inputs, output) -> None:
        if isinstance(output, torch.Tensor) and output.ndim == 4:
            peaks.append(output.numel() * ratio * 2)

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, FiLMAffine)):
            hooks.append(module.register_forward_hook(record))
    try:
        with torch.no_grad():
            model.eval()(image, condition)
    finally:
        for hook in hooks:
            hook.remove()
    return max(peaks, default=0)


def _camera_condition(condition: torch.Tensor, camera: str) -> torch.Tensor:
    result = condition.clone()
    result[:, 10:22] = 0.0
    if camera == "main":
        result[:, (10, 14, 18)] = 1.0
    else:
        result[:, (12, 15, 20)] = 1.0
    result[:, 22:24] = 1.0
    return result


def _quality_metrics(
    teacher: nn.Module,
    candidate: nn.Module,
    image: torch.Tensor,
    clean: torch.Tensor,
    condition: torch.Tensor,
) -> tuple[float, float, float, float]:
    teacher.eval().cpu()
    candidate.eval().cpu()
    camera_drops = []
    ssim_drops = []
    delta_e_proxies = []
    with torch.no_grad():
        for camera in ("main", "tele"):
            camera_condition = _camera_condition(condition, camera)
            teacher_output = torch.clamp(image - teacher(image, camera_condition), 0.0, 1.0)
            candidate_output = torch.clamp(image - candidate(image, camera_condition), 0.0, 1.0)
            camera_drops.append(max(0.0, raw_psnr(teacher_output, clean) - raw_psnr(candidate_output, clean)))
            ssim_drops.append(max(0.0, global_ssim(teacher_output, clean) - global_ssim(candidate_output, clean)))
            teacher_rgb = fixed_reference_isp(teacher_output, camera_condition)
            candidate_rgb = fixed_reference_isp(candidate_output, camera_condition)
            delta_e_proxies.append(float((teacher_rgb - candidate_rgb).abs().mean() * 10.0))
    return max(camera_drops), max(ssim_drops), max(delta_e_proxies), max(camera_drops)


def _benchmark_reference_onnx(path: Path, image: torch.Tensor, condition: torch.Tensor) -> float:
    session = onnxruntime.InferenceSession(str(path), providers=("CPUExecutionProvider",))
    input_shape = session.get_inputs()[0].shape
    expected_height, expected_width = int(input_shape[-2]), int(input_shape[-1])
    benchmark_image = image
    if image.shape[-2:] != (expected_height, expected_width):
        benchmark_image = functional.interpolate(
            image, size=(expected_height, expected_width), mode="bilinear", align_corners=False
        )
    feeds = {"packed_raw": benchmark_image.numpy(), "condition": condition.numpy()}
    session.run(None, feeds)
    samples = []
    for _ in range(5):
        started = time.perf_counter()
        session.run(None, feeds)
        samples.append((time.perf_counter() - started) * 1000.0)
    return float(np.percentile(samples, 95))


def _copy_release_profiles(release_dir: Path) -> dict[str, Path]:
    mapping = {
        "condition_schema": Path("configs/release/condition_schema_v2.json"),
        "sensor_profiles": Path("configs/release/sensor_profiles_ryyb.json"),
        "unpack_profiles": Path("configs/release/unpack_profiles_ryyb.json"),
        "raw_domain_profile": Path("configs/release/raw_domain_profile_v7_0.json"),
        "bpc_profiles": Path("configs/release/bpc_profiles_ryyb.json"),
        "lsc_profiles": Path("configs/release/lsc_profiles_ryyb.json"),
        "reference_isp_profile": Path("configs/release/reference_isp_profile.json"),
        "noise_profiles": Path("configs/release/noise_profiles_ryyb.json"),
        "buffer_contract": Path("configs/release/buffer_contract_v1.json"),
        "quant_policy": Path("configs/release/quant_policy_v7_0_mixed.json"),
    }
    copied = {}
    for name, source in mapping.items():
        target = release_dir / source.name
        shutil.copy2(source, target)
        copied[name] = target
    return copied


def _write_lsq_gradient_audit(model: nn.Module, path: Path) -> dict[str, object]:
    layers = {}
    all_passed = True
    for name, quantizer in iter_quantizers(model):
        audit = quantizer.audit()
        if not audit["per_channel"]:
            continue
        expected_count = int(audit["gradient_element_count"])
        expected_factor = 1.0 / (expected_count * 127) ** 0.5 if expected_count else 0.0
        actual_factor = float(audit["gradient_factor"])
        relative_error = abs(actual_factor - expected_factor) / max(expected_factor, 1e-20)
        passed = expected_count > 0 and relative_error <= 1e-7
        all_passed = all_passed and passed
        layers[name] = {
            "channel_axis": audit["channel_axis"],
            "n_channel": expected_count,
            "q_positive": 127,
            "expected_factor": expected_factor,
            "actual_factor": actual_factor,
            "relative_error": relative_error,
            "passed": passed,
        }
    report = {"definition": "1/sqrt(N_channel*127)", "layers": layers, "all_passed": all_passed}
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def run_v7_pipeline(config: V70PipelineConfig) -> dict[str, object]:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loader, smoke_only = _loader(config)
    phase1_loader, phase1_smoke_only = _loader(config, full_size=True)
    calibration_loader, calibration_smoke_only = _loader(config, calibration=True)
    image, clean, condition = _first_inputs(loader)

    teacher = ConditionalNAFNetW32Teacher()
    student = build_mobile_nafnet_w16()
    teacher_report = train_supervised_stage(
        teacher, loader, _stage_config(config, "teacher_fp32", config.teacher_steps, 2e-4)
    )
    student_report = train_supervised_stage(
        student, loader, _stage_config(config, "student_fp32", config.student_steps, 2e-4)
    )
    kd_report = train_distillation_stage(
        teacher, student, loader, _stage_config(config, "student_kd_temporal", config.kd_steps, 1e-4)
    )

    pruner = StructuredMobileNAFPruner()
    fixed_dir = output_dir / "fixed_topology"
    fixed_model = copy.deepcopy(student).cpu()
    pruning_report = pruner.prune_to_feature_channels(
        fixed_model, (image, condition), [(image, condition)], V7_FIXED_FEATURE_CHANNELS
    )
    frozen = freeze_topology(fixed_model, fixed_dir / "fp16_topology")
    recovery_initial = train_distillation_stage(
        teacher, fixed_model, loader,
        _stage_config(config, "fixed_topology_recovery", config.pruning_recovery_steps, 5e-5, fixed_dir / "training"),
    )
    recovery_raw_drop, recovery_ssim_drop, _, _ = _quality_metrics(teacher, fixed_model, image, clean, condition)
    recovery_extension = None
    if (recovery_raw_drop > 0.10 or recovery_ssim_drop > 0.002) and config.pruning_recovery_max_steps > config.pruning_recovery_steps:
        recovery_extension = train_distillation_stage(
            teacher, fixed_model, loader,
            _stage_config(config, "fixed_topology_recovery_extension",
                          config.pruning_recovery_max_steps - config.pruning_recovery_steps, 2e-5, fixed_dir / "training"),
        )
    recovery = {
        "default_steps": config.pruning_recovery_steps,
        "maximum_steps": config.pruning_recovery_max_steps,
        "quality_after_default": {"raw_psnr_drop_db": recovery_raw_drop, "ssim_drop": recovery_ssim_drop},
        "extended_to_maximum": recovery_extension is not None,
        "initial": recovery_initial,
        "extension": recovery_extension,
    }
    phase1 = train_supervised_stage(
        fixed_model, phase1_loader,
        _stage_config(config, "fixed_topology_phase1_fullsize", config.phase1_steps, 1e-5, fixed_dir / "training"),
    )
    q1_dir = fixed_dir / "q1_probe"
    qat_model, q1_report = train_qat(
        fixed_model, loader,
        lambda: _calibration_batches(calibration_loader, config.calibration_frames, calibration_smoke_only),
        QatPolicy(),
        QatTrainingConfig(output_dir=str(q1_dir), device=config.device, q1_steps=config.q1_steps,
                          q2_steps=config.q2_steps, q3_steps=config.q3_steps,
                          checkpoint_interval=max(config.q1_steps, 1), run_through_phase="q1"),
        teacher=teacher,
    )
    q1_checkpoint = q1_dir / "checkpoints" / f"q1_step_{config.q1_steps}.pt"
    if not q1_checkpoint.is_file():
        raise RuntimeError("V7.0 固定拓扑缺少 Q1 续训 Checkpoint")
    saturation_probe = _tune_activation_ranges(qat_model, calibration_loader, config.calibration_frames, calibration_smoke_only)
    if not saturation_probe["passed"]:
        raise RuntimeError("V7.0 固定拓扑激活范围未通过 0.1% 门禁")
    checkpoint_payload = torch.load(q1_checkpoint, map_location="cpu", weights_only=False)
    checkpoint_payload["model"] = qat_model.state_dict()
    checkpoint_payload["post_q1_range_tuning"] = saturation_probe["range_tuning_history"]
    torch.save(checkpoint_payload, q1_checkpoint)

    final_qat_model, final_qat_report = train_qat(
        fixed_model,
        loader,
        lambda: _calibration_batches(
            calibration_loader, config.calibration_frames, calibration_smoke_only
        ),
        QatPolicy(),
        QatTrainingConfig(
            output_dir=str(output_dir / "fixed_q2_q3"),
            device=config.device,
            q1_steps=config.q1_steps,
            q2_steps=config.q2_steps,
            q3_steps=config.q3_steps,
            checkpoint_interval=max(config.q1_steps, config.q2_steps, config.q3_steps, 1),
            resume_from=str(q1_checkpoint),
            run_through_phase="q3",
        ),
        teacher=teacher,
    )
    dynamic_affine_report = final_qat_report["film_audit"]
    if config.export_mode == "release" and not dynamic_affine_report["all_passed"]:
        raise RuntimeError("V7.0 FiLM 三路径量化审计失败")
    lsq_gradient_path = output_dir / "lsq_gradient_audit_v7_0.json"
    lsq_gradient_report = _write_lsq_gradient_audit(final_qat_model, lsq_gradient_path)
    if config.export_mode == "release" and not lsq_gradient_report["all_passed"]:
        raise RuntimeError("V7.0 Per-channel LSQ Gradient Factor 审计失败")
    prepare_qdq_export(final_qat_model)

    release_dir = output_dir / "release_v7_0"
    release_dir.mkdir(parents=True, exist_ok=True)
    final_onnx_report = export_fixed_model(
        final_qat_model,
        release_dir,
        config.export_mode,
        mixed_precision_boundary=True,
        filename="dark_preview_ryyb_4x3_v7_0_mixed.onnx",
    )["RYYB_4X3"]
    weights_path = release_dir / "model_v7_0_mixed_qat.safetensors"
    shutil.copy2(final_qat_report["qat_weights"], weights_path)
    topology_path = release_dir / "topology_v7_0_fixed.json"
    topology = fixed_model.topology_manifest()
    fixed_parameter_count = sum(parameter.numel() for parameter in fixed_model.parameters())
    fixed_release_macs = estimate_macs_at_shape(fixed_model, image, condition)
    topology.update({
        "fixed_topology_id": V7_FIXED_TOPOLOGY_ID,
        "parameter_count": fixed_parameter_count,
        "macs_at_release_shape": fixed_release_macs,
        "weights_file": weights_path.name,
        "weights_sha256": sha256_file(weights_path),
        "quantized_wrapper": "fixed_v7_0_mixed_lsqplus_int8_only",
    })
    topology_path.write_text(json.dumps(topology, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    copied_profiles = _copy_release_profiles(release_dir)
    fixed_topology_report_path = release_dir / "fixed_topology_report_v7_0.md"
    fixed_topology_report_path.write_text(
        "# V7.0 固定拓扑报告\n\n"
        f"- Topology ID：`{V7_FIXED_TOPOLOGY_ID}`\n"
        "- Feature Width：`[16,32,48,112]`\n"
        f"- 参数量：`{fixed_parameter_count}`\n"
        f"- 发布 Shape MAC：`{fixed_release_macs}`\n"
        "- 结构选择：产品决策已冻结，不执行候选排序。\n",
        encoding="utf-8",
    )
    q0_path = release_dir / "q0_fp_calibration_report_v7_0.json"
    q0_path.write_text(
        json.dumps(
            {"quantizers": q1_report["q0"], "fp_equivalence": q1_report["q0_fp_equivalence"]},
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(lsq_gradient_path, release_dir / lsq_gradient_path.name)
    lsq_gradient_release_path = release_dir / lsq_gradient_path.name
    dynamic_affine_audit_path = release_dir / "film_quantization_audit_v7_0.json"
    dynamic_affine_audit_path.write_text(
        json.dumps(dynamic_affine_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lite_sca_report = audit_lite_sca_quantization(final_qat_model)
    if lite_sca_report["lite_sca_count"] != 8 or not lite_sca_report["all_quantized"]:
        raise RuntimeError("V7.0 Lite-SCA 数量或量化边界审计失败")
    lite_sca_audit_path = release_dir / "lite_sca_quantization_audit_v7_0.json"
    lite_sca_audit_path.write_text(
        json.dumps(lite_sca_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    dma_pool = DmaBufPoolContract()
    dma_pool.import_once(0, 10, 2048 * 1536 * 2)
    dma_pool.submit(DmaBufFrame(0, 10, 0, 4096, 2048, 1536, 1))
    dma_pool.signal_consumer_ready(0, 2)
    dma_pool.release(0, 2)
    buffer_simulation_path = release_dir / "buffer_contract_simulation.json"
    buffer_simulation_path.write_text(
        json.dumps(dma_pool.audit(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    onnx_path = release_dir / "dark_preview_ryyb_4x3_v7_0_mixed.onnx"
    om_report = compile_single_om(OmCompileConfig(
        onnx_path=str(onnx_path),
        output_dir=str(release_dir / "om"),
        soc_version=config.soc_version,
        profile_mode=config.export_mode,
        artifact_stem="dark_preview_ryyb_4x3_v7_0_int8_fp16",
        report_filename="atc_compile_report_v7_0.json",
    ))
    atc_report_path = release_dir / "om" / "atc_compile_report_v7_0.json"
    onnx_report_path = release_dir / "onnx_export_report.json"
    artifacts = {
        "weights": weights_path,
        "topology": topology_path,
        **copied_profiles,
        "onnx": onnx_path,
        "fixed_topology_report": fixed_topology_report_path,
        "q0_fp_calibration": q0_path,
        "lsq_gradient_audit": lsq_gradient_release_path,
        "film_quantization_audit": dynamic_affine_audit_path,
        "lite_sca_audit": lite_sca_audit_path,
        "onnx_export_report": onnx_report_path,
        "buffer_contract_simulation": buffer_simulation_path,
        "atc_compile_report": atc_report_path,
    }
    manifest = build_v7_engineering_manifest(
        release_dir / "model_manifest_v7_0.json",
        artifacts,
        om_report.get("om_path"),
        profile_mode=config.export_mode,
        compile_height=int(final_onnx_report["compile_height"]),
        compile_width=int(final_onnx_report["compile_width"]),
    )
    final_qat_summary = {
        "policy": final_qat_report["policy"],
        "config": final_qat_report["config"],
        "config_hash": final_qat_report["config_hash"],
        "resumed_from": final_qat_report["resumed_from"],
        "q0_quantizer_count": len(final_qat_report["q0"]),
        "q3_freeze_max_abs_drift": final_qat_report["q3_freeze_max_abs_drift"],
        "run_through_phase": final_qat_report["run_through_phase"],
        "history": final_qat_report["history"],
        "quantizer_count": len(final_qat_report["quantizers"]),
        "film_audit": final_qat_report["film_audit"],
        "full_report_local_path": str(
            output_dir / "fixed_q2_q3" / "QAT训练与量化审计.json"
        ),
        "limitations": final_qat_report["limitations"],
    }

    summary = {
        "status": "v7_0_engineering_completed",
        "v7_0_architecture_frozen": True,
        "fixed_topology_id": V7_FIXED_TOPOLOGY_ID,
        "topology_selection_complete": True,
        "quantization_semantics_frozen": True,
        "config": asdict(config),
        "smoke_only": smoke_only,
        "lite_sca_target_pending": True,
        "dynamic_affine_target_pending": True,
        "target_validated": False,
        "release_ready": False,
        "stages": {
            "teacher": teacher_report,
            "student": student_report,
            "kd_temporal_attention": kd_report,
            "fixed_topology": {"pruning": asdict(pruning_report), "frozen": frozen, "recovery": recovery, "phase1": phase1},
            "q1": {"q0": q1_report["q0"], "q0_fp_equivalence": q1_report["q0_fp_equivalence"], "history": q1_report["history"], "saturation": saturation_probe},
            "fixed_q2_q3": final_qat_summary,
            "film_quantization": dynamic_affine_report,
            "lsq_gradient": lsq_gradient_report,
            "lite_sca_quantization": lite_sca_report,
            "final_onnx": final_onnx_report,
            "om": om_report,
        },
        "manifest": manifest,
        "limitations": [
            "SIDD smoke_only 只能证明固定拓扑工程链路",
            "没有商用 ATC/麒麟9000，Dynamic Affine Fusion 与 100% NPU 未验证",
            "Lite-SCA 目标算子融合、DDR访问和功耗未验证",
            "0.2ms Fence同步、8ms P95、功耗与热稳态未验证",
        ],
    }
    summary_path = output_dir / "V7.0全流程摘要.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI RAW Denoise V7.0 完整开发流水线")
    parser.add_argument("--config", default="configs/train/v7_0_cpu_全流程.yaml")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = V70PipelineConfig.from_yaml(args.config)
    result = run_v7_pipeline(config)
    print(json.dumps({
        "status": result["status"],
        "fixed_topology_id": result["fixed_topology_id"],
        "output_dir": config.output_dir,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
