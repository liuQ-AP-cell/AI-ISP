from dataclasses import asdict
from pathlib import Path

import pytest

from ai_isp.pipeline_v6_3 import V63PipelineConfig, V6_3_CANDIDATE_TOPOLOGIES


def test_v6_3_smoke_config_loads_complete_flow() -> None:
    config = V63PipelineConfig.from_yaml(Path("configs/train/v6_3_cpu_全流程.yaml"))
    assert config.export_mode == "smoke"
    assert config.calibration_frames == 8
    assert all(asdict(config)[name] > 0 for name in (
        "teacher_steps", "student_steps", "kd_steps", "phase1_steps",
        "q1_steps", "q2_steps", "q3_steps",
    ))
    assert set(V6_3_CANDIDATE_TOPOLOGIES) == {"M112-16", "S3-48-16", "P36H-16"}
    assert all(all(channel % 16 == 0 for channel in topology)
               for topology in V6_3_CANDIDATE_TOPOLOGIES.values())


def test_v6_3_release_schedule_and_balanced_batches_are_fail_closed() -> None:
    release = V63PipelineConfig.from_yaml(Path("configs/train/v6_3_量产训练.yaml"))
    assert release.export_mode == "release"
    assert (release.patch_batch_size, release.full_batch_size, release.calibration_batch_size) == (8, 1, 1)
    invalid = asdict(release)
    invalid["q1_steps"] = 1999
    with pytest.raises(ValueError, match="Phase1=10k、Q1=2k"):
        V63PipelineConfig(**invalid)
    invalid = asdict(release)
    invalid["patch_batch_size"] = 1
    with pytest.raises(ValueError, match="Patch"):
        V63PipelineConfig(**invalid)
