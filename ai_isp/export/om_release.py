"""V7.0 单一固定拓扑 RYYB OM 编译适配、失败闭锁与发布清单。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class OmCompileConfig:
    onnx_path: str
    output_dir: str
    soc_version: str
    atc_executable: str = "atc"
    framework: int = 5
    precision_mode: str = "must_keep_origin_dtype"
    profile_mode: str = "release"
    artifact_stem: str = "dark_preview_ryyb_4x3_v7_0_int8_fp16"
    report_filename: str = "atc_compile_report_v7_0.json"


def compile_single_om(config: OmCompileConfig) -> dict[str, object]:
    """只允许一个固定 Shape ONNX；缺少商用工具链时返回明确的未就绪报告。"""

    onnx_path = Path(config.onnx_path)
    if not onnx_path.exists():
        raise FileNotFoundError(onnx_path)
    executable = shutil.which(config.atc_executable)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / config.report_filename
    prefix = output_dir / config.artifact_stem
    om_path = prefix.with_suffix(".om")
    if config.profile_mode != "release":
        report = {
            "available": False,
            "release_ready": False,
            "reason": "smoke Shape 不允许进入 ATC/OM 发布编译",
            "om_path": str(om_path),
            "om_sha256": "",
            "config": asdict(config),
        }
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return report
    if executable is None:
        report = {
            "available": False,
            "release_ready": False,
            "reason": "本机没有目标商用 DDK/ATC；禁止用 CPU 或伪 OM 代替",
            "om_path": str(om_path),
            "om_sha256": "",
            "config": asdict(config),
        }
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return report
    command = [
        executable,
        f"--model={onnx_path}",
        f"--framework={config.framework}",
        f"--output={prefix}",
        f"--soc_version={config.soc_version}",
        "--input_shape=packed_raw:1,4,768,1024;condition:1,24",
        f"--precision_mode={config.precision_mode}",
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True, encoding="utf-8")
    report = {
        "available": completed.returncode == 0 and om_path.exists(),
        "release_ready": False,
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
        "om_path": str(om_path),
        "om_sha256": sha256_file(om_path) if om_path.exists() else "",
        "config": asdict(config),
        "mandatory_next_gate": "麒麟9000 100% NPU、6/8/9/10ms、4K30整链和热稳态",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


V7_FIXED_TOPOLOGY_ID = "V7-FIXED-16x32x48x112"
V7_REQUIRED_ARTIFACTS = {
    "weights", "topology", "fixed_topology_report", "condition_schema",
    "sensor_profiles", "unpack_profiles", "raw_domain_profile", "bpc_profiles",
    "lsc_profiles", "reference_isp_profile", "noise_profiles", "buffer_contract",
    "quant_policy", "q0_fp_calibration", "lsq_gradient_audit", "film_quantization_audit",
    "lite_sca_audit", "onnx", "onnx_export_report", "buffer_contract_simulation",
    "atc_compile_report",
}


def _promote_manifest(manifest: dict[str, object], target_evidence: dict[str, bool]) -> dict[str, object]:
    required = {
        "real_ryyb_quality",
        "bpc_contract",
        "lite_sca_no_fallback",
        "dynamic_affine_no_fp16_fallback",
        "npu_coverage_100_percent",
        "latency_6_8_9_10ms",
        "photo_preview_30fps",
        "dmabuf_contract",
        "power_thermal_stability",
        "ten_thousand_frames",
        "rollback_verified",
    }
    if set(target_evidence) != required:
        raise ValueError("目标端证据键不完整")
    failed = sorted(name for name, passed in target_evidence.items() if not passed)
    if failed:
        raise RuntimeError(f"目标端发布门禁未通过: {failed}")
    promoted = json.loads(json.dumps(manifest))
    promoted["lite_sca_target_pending"] = False
    promoted["dynamic_affine_target_pending"] = False
    promoted["target_validated"] = True
    promoted["release_ready"] = True
    promoted["target_evidence"] = target_evidence
    return promoted


def build_v7_engineering_manifest(
    path: str | Path,
    artifacts: dict[str, str | Path],
    om_path: str | Path | None = None,
    profile_mode: str = "release",
    compile_height: int = 768,
    compile_width: int = 1024,
) -> dict[str, object]:
    """生成 V7.0 固定拓扑工程清单，目标端证据缺失时强制失败闭锁。"""

    if profile_mode not in ("smoke", "release"):
        raise ValueError("profile_mode 只允许 smoke/release")
    if compile_height <= 0 or compile_width <= 0:
        raise ValueError("compile Shape 必须为正数")
    missing = sorted(V7_REQUIRED_ARTIFACTS - set(artifacts))
    extra = sorted(set(artifacts) - V7_REQUIRED_ARTIFACTS)
    if missing or extra:
        raise ValueError(f"V7.0 制品键不完整: missing={missing}, extra={extra}")
    resolved = {name: Path(value) for name, value in artifacts.items()}
    for name, artifact in resolved.items():
        if not artifact.is_file():
            raise FileNotFoundError(f"V7.0 制品不存在 {name}: {artifact}")
    if resolved["weights"].name != "model_v7_0_mixed_qat.safetensors":
        raise ValueError("V7.0 最终权重命名非法")
    topology = json.loads(resolved["topology"].read_text(encoding="utf-8"))
    if topology.get("fixed_topology_id") != V7_FIXED_TOPOLOGY_ID:
        raise ValueError("V7.0 固定拓扑 ID 不匹配")
    if topology.get("feature_channels") != [16, 32, 48, 112]:
        raise ValueError("V7.0 Feature Width 必须为 [16,32,48,112]")
    if topology.get("parameter_count") != 695284:
        raise ValueError("V7.0 参数量必须为 695284")
    if topology.get("macs_at_release_shape") != 31004354048:
        raise ValueError("V7.0 发布 Shape MAC 必须为 31004354048")
    manifest_path = Path(path)
    om = Path(om_path) if om_path else None

    def portable_path(artifact: Path) -> str:
        try:
            return artifact.resolve().relative_to(manifest_path.parent.resolve()).as_posix()
        except ValueError:
            return str(artifact)

    manifest = {
        "manifest_version": "7.0.0-engineering",
        "architecture_version": "7.0",
        "v7_0_architecture_frozen": True,
        "fixed_topology_id": V7_FIXED_TOPOLOGY_ID,
        "topology_selection_complete": True,
        "quantization_semantics_frozen": True,
        "lite_sca_target_pending": True,
        "dynamic_affine_target_pending": True,
        "target_validated": False,
        "release_ready": False,
        "smoke_only": profile_mode == "smoke",
        "profile_mode": profile_mode,
        "model_name": "Conditional MobileNAFNet Dark Preview V7.0 Fixed",
        "feature_channels": [16, 32, 48, 112],
        "parameter_count": 695284,
        "macs_at_release_shape": 31004354048,
        "input": {
            "packed_raw": {"shape": [1, 4, compile_height, compile_width], "dtype": "float16"},
            "condition": {"shape": [1, 24], "dtype": "float32", "cast_count": 1},
            "channels": ["R", "Yr", "Yb", "B"],
        },
        "output": {"noise_pred": {"shape": [1, 4, compile_height, compile_width], "dtype": "float16"}},
        "release_shape_target": [1, 4, 768, 1024],
        "precision_policy": "fixed_v7_0_mixed_lsqplus_int8_only",
        "artifact_layout": "single_static_ryyb_4x3_v7_0_smoke" if profile_mode == "smoke" else "single_static_ryyb_4x3_v7_0",
        "artifacts": {
            name: {"path": portable_path(artifact), "sha256": sha256_file(artifact)}
            for name, artifact in sorted(resolved.items())
        },
        "unpack_profile_hash": sha256_file(resolved["unpack_profiles"]),
        "bpc_profile_hash": sha256_file(resolved["bpc_profiles"]),
        "lsc_profile_hash": sha256_file(resolved["lsc_profiles"]),
        "buffer_contract_version": "v1",
        "om": {
            "available": bool(om and om.is_file()),
            "path": portable_path(om) if om else "om/dark_preview_ryyb_4x3_v7_0_int8_fp16.om",
            "sha256": sha256_file(om) if om and om.is_file() else "",
        },
        "latency_budget_ms": {"p50": 6.0, "p95": 8.0, "p99": 9.0, "hard_timeout": 10.0},
        "mandatory_target_validation": [
            "真实主摄/长焦RYYB完整训练、盲测及分桶画质",
            "Q0真正FP校准、LSQ梯度和FiLM三路径审计通过",
            "目标DDK Lite-SCA和Dynamic Affine无回退",
            "麒麟9000 100% NPU、6/8/9/10ms和30fps",
            "DMA-BUF零拷贝、10000帧、功耗和热稳态",
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def promote_v7_manifest(manifest: dict[str, object], target_evidence: dict[str, bool]) -> dict[str, object]:
    """全部目标端证据为真后才允许提升 V7.0 Manifest。"""

    promoted = _promote_manifest(manifest, target_evidence)
    promoted["v7_0_architecture_frozen"] = True
    promoted["topology_selection_complete"] = True
    promoted["quantization_semantics_frozen"] = True
    return promoted
