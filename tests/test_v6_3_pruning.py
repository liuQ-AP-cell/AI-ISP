import torch

from ai_isp.models import build_mobile_nafnet_w16
from ai_isp.pruning import NAFNetPruningValidator, StructuredMobileNAFPruner


def test_v6_3_target_band_topology_is_real_and_valid() -> None:
    torch.manual_seed(9)
    model = build_mobile_nafnet_w16()
    image = torch.rand(1, 4, 32, 32)
    condition = torch.rand(1, 24)
    report = StructuredMobileNAFPruner().prune_to_feature_channels(
        model, (image, condition), [(image, condition)], (16, 32, 48, 128)
    )
    assert report.feature_channels == (16, 32, 48, 128)
    assert report.parameter_count_before == 947_300
    assert report.parameter_count_after == 822_628
    assert 0.13 <= report.parameter_reduction <= 0.14
    assert 0.14 <= report.mac_reduction <= 0.15
    assert all(width % 16 == 0 for width in report.feature_channels)
    NAFNetPruningValidator().assert_valid(model, image, condition)
