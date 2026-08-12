from dataclasses import asdict
from pathlib import Path

import pytest

from ai_isp.models import V7_FIXED_FEATURE_CHANNELS, V7_FIXED_TOPOLOGY_ID
from ai_isp.pipeline_v7_0 import V70PipelineConfig


def test_v7_smoke_config_loads_complete_fixed_flow() -> None:
    config = V70PipelineConfig.from_yaml(Path("configs/train/v7_0_cpu_全流程.yaml"))
    assert config.export_mode == "smoke"
    assert config.calibration_frames == 8
    assert all(asdict(config)[name] > 0 for name in (
        "teacher_steps", "student_steps", "kd_steps", "phase1_steps",
        "q1_steps", "q2_steps", "q3_steps",
    ))
    assert V7_FIXED_TOPOLOGY_ID == "V7-FIXED-16x32x48x112"
    assert V7_FIXED_FEATURE_CHANNELS == (16, 32, 48, 112)
    assert all(channel % 16 == 0 for channel in V7_FIXED_FEATURE_CHANNELS)


def test_v7_release_schedule_and_balanced_batches_are_fail_closed() -> None:
    release = V70PipelineConfig.from_yaml(Path("configs/train/v7_0_量产训练.yaml"))
    assert release.export_mode == "release"
    assert (release.patch_batch_size, release.full_batch_size, release.calibration_batch_size) == (8, 1, 1)
    invalid = asdict(release)
    invalid["q1_steps"] = 1999
    with pytest.raises(ValueError, match="P1=10k、Q1=2k"):
        V70PipelineConfig(**invalid)
    invalid = asdict(release)
    invalid["patch_batch_size"] = 1
    with pytest.raises(ValueError, match="Patch"):
        V70PipelineConfig(**invalid)
