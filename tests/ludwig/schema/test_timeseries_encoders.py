"""Tests for timeseries-specific encoders (PatchTST, N-BEATS) and metrics (MASE, sMAPE)."""

import pytest
import torch


class TestPatchTSTEncoder:
    def test_forward_1d(self):
        from ludwig.encoders.timeseries_encoders import PatchTSTEncoder

        enc = PatchTSTEncoder(
            max_sequence_length=64,
            patch_size=8,
            patch_stride=4,
            d_model=32,
            num_heads=4,
            num_layers=1,
            ffn_dim=64,
            output_size=16,
        )
        x = torch.randn(4, 64)
        out = enc(x)
        assert out["encoder_output"].shape == (4, 16)

    def test_forward_multichannel(self):
        from ludwig.encoders.timeseries_encoders import PatchTSTEncoder

        enc = PatchTSTEncoder(
            max_sequence_length=64,
            patch_size=8,
            patch_stride=4,
            d_model=32,
            num_heads=4,
            num_layers=1,
            ffn_dim=64,
            output_size=16,
        )
        x = torch.randn(4, 64, 3)
        out = enc(x)
        assert out["encoder_output"].shape == (4, 16)

    @pytest.mark.parametrize(
        "length,patch_size,patch_stride,num_patches",
        [
            (32, 16, 8, 3),  # the patches fit the length
            (30, 16, 8, 3),
            (17, 16, 8, 2),
            (30, 16, 1, 15),
            (30, 4, 8, 5),  # gaps between the patches
            (10, 16, 8, 1),  # shorter than a patch
        ],
    )
    def test_newest_value_is_used(self, length, patch_size, patch_stride, num_patches):
        from ludwig.encoders.timeseries_encoders import PatchTSTEncoder

        enc = PatchTSTEncoder(
            max_sequence_length=length,
            patch_size=patch_size,
            patch_stride=patch_stride,
            d_model=32,
            num_heads=4,
            num_layers=1,
            ffn_dim=64,
            output_size=16,
        ).eval()
        assert enc.pos_embed.shape[1] == num_patches

        x = torch.arange(2.0 * length).reshape(2, length).requires_grad_()
        enc(x)["encoder_output"].square().sum().backward()
        is_used = (x.grad != 0).any(dim=0)
        assert is_used[-1]
        if patch_stride <= patch_size:
            assert is_used.all()

    def test_patch_of_repeated_padding_is_ignored(self):
        from ludwig.encoders.timeseries_encoders import PatchTSTEncoder

        enc = PatchTSTEncoder(max_sequence_length=30, d_model=32, num_heads=4, num_layers=1, output_size=16).eval()
        x = torch.randn(4, 30)
        mask = torch.arange(30).expand(4, 30) < 16
        out = enc(x, mask=mask)["encoder_output"]
        # The third patch only has padding, so its position does not matter.
        torch.nn.init.ones_(enc.pos_embed[:, 2])
        torch.testing.assert_close(enc(x, mask=mask)["encoder_output"], out)
        assert not torch.allclose(enc(x)["encoder_output"], out)

    def test_schema_roundtrip(self):
        from ludwig.schema.encoders.timeseries_encoders import PatchTSTConfig

        cfg = PatchTSTConfig.model_validate({"type": "patchtst", "patch_size": 32, "num_layers": 2})
        assert cfg.patch_size == 32
        assert cfg.num_layers == 2


class TestNBEATSEncoder:
    def test_forward_1d(self):
        from ludwig.encoders.timeseries_encoders import NBEATSEncoder

        enc = NBEATSEncoder(
            max_sequence_length=64,
            num_stacks=2,
            num_blocks=2,
            num_layers=2,
            layer_size=64,
            output_size=32,
        )
        x = torch.randn(4, 64)
        out = enc(x)
        assert out["encoder_output"].shape == (4, 32)

    def test_forward_multichannel(self):
        from ludwig.encoders.timeseries_encoders import NBEATSEncoder

        enc = NBEATSEncoder(
            max_sequence_length=64,
            num_stacks=2,
            num_blocks=2,
            num_layers=2,
            layer_size=64,
            output_size=32,
        )
        x = torch.randn(4, 64, 3)
        out = enc(x)
        assert out["encoder_output"].shape == (4, 32)

    def test_schema_roundtrip(self):
        from ludwig.schema.encoders.timeseries_encoders import NBEATSConfig

        cfg = NBEATSConfig.model_validate({"type": "nbeats", "num_stacks": 3})
        assert cfg.num_stacks == 3


class TestTimeseriesMetrics:
    def test_mase_metric(self):
        from ludwig.constants import MEAN_ABSOLUTE_SCALED_ERROR
        from ludwig.modules.metric_registry import get_metric_registry

        registry = get_metric_registry()
        assert MEAN_ABSOLUTE_SCALED_ERROR in registry

    def test_smape_metric(self):
        from ludwig.constants import SYMMETRIC_MEAN_ABSOLUTE_PERCENTAGE_ERROR
        from ludwig.modules.metric_registry import get_metric_registry

        registry = get_metric_registry()
        assert SYMMETRIC_MEAN_ABSOLUTE_PERCENTAGE_ERROR in registry

    def test_mase_forward(self):
        from ludwig.distributed import init_dist_strategy
        from ludwig.modules.metric_modules import MASEMetric

        init_dist_strategy("local")
        metric = MASEMetric()
        preds = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        target = torch.tensor([[1.1, 2.1, 3.1, 4.1]])
        metric.update(preds, target)
        # An error of 0.1 per step, relative to the naive error of 1 per step.
        assert metric.compute().item() == pytest.approx(0.1)

    def test_smape_forward(self):
        from ludwig.modules.metric_modules import SMAPEMetric

        metric = SMAPEMetric()
        preds = torch.tensor([[1.0, 2.0, 3.0]])
        target = torch.tensor([[1.0, 2.0, 3.0]])
        val = metric.get_current_value(preds, target)
        assert val.item() < 1e-6  # perfect forecast -> 0
