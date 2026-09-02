"""Official PatchTSMixer adapted for DI-only forecasting."""

import torch
from torch import nn
from transformers import (
    PatchTSMixerConfig,
    PatchTSMixerForPrediction,
)

from forecasting_model.config import (
    CONFIGURATIONS,
    DI_CHANNEL,
    D_MODEL,
    DROPOUT,
    EXPANSION_FACTOR,
    GATED_ATTENTION,
    HORIZON,
    LOOKBACK,
    NUM_MIXER_BLOCKS,
    PATCH_LENGTH,
    PATCH_STRIDE,
)


class DiscussionIntensityTSMixer(nn.Module):
    """
    PatchTSMixer configured to use historical A/B/C/D features
    and forecast only future Discussion Intensity.
    """

    def __init__(self, num_input_channels: int):
        super().__init__()

        self.num_input_channels = num_input_channels

        model_config = PatchTSMixerConfig(
            context_length=LOOKBACK,
            prediction_length=HORIZON,
            patch_length=PATCH_LENGTH,
            patch_stride=PATCH_STRIDE,
            num_input_channels=num_input_channels,
            d_model=D_MODEL,
            expansion_factor=EXPANSION_FACTOR,
            num_layers=NUM_MIXER_BLOCKS,
            dropout=DROPOUT,
            head_dropout=DROPOUT,
            mode="mix_channel",
            gated_attn=GATED_ATTENTION,
            self_attn=False,
            scaling=None,
            loss="mse",
            prediction_channel_indices=[DI_CHANNEL],
        )

        self.backbone = PatchTSMixerForPrediction(model_config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x:
            Historical inputs with shape:
            (batch, 14, input_channels)

        Returns
        -------
        DI predictions with shape:
            (batch, 7)
        """

        if x.ndim != 3:
            raise ValueError(
                f"Expected a 3D input, but found shape {tuple(x.shape)}."
            )

        if x.shape[1] != LOOKBACK:
            raise ValueError(
                f"Expected {LOOKBACK} historical days, "
                f"but found {x.shape[1]}."
            )

        if x.shape[2] != self.num_input_channels:
            raise ValueError(
                f"Expected {self.num_input_channels} channels, "
                f"but found {x.shape[2]}."
            )

        outputs = self.backbone(
            past_values=x,
            return_loss=False,
        )

        predictions = outputs.prediction_outputs

        # PatchTSMixer normally returns one channel because
        # prediction_channel_indices=[0].
        if predictions.shape[-1] == 1:
            di_predictions = predictions.squeeze(-1)

        # Compatibility safeguard for versions returning all channels.
        elif predictions.shape[-1] == self.num_input_channels:
            di_predictions = predictions[:, :, DI_CHANNEL]

        else:
            raise ValueError(
                "Unexpected PatchTSMixer output shape: "
                f"{tuple(predictions.shape)}"
            )

        expected_shape = (x.shape[0], HORIZON)

        if tuple(di_predictions.shape) != expected_shape:
            raise ValueError(
                f"Expected DI output shape {expected_shape}, "
                f"but found {tuple(di_predictions.shape)}."
            )

        return di_predictions


def build_model(configuration: str) -> DiscussionIntensityTSMixer:
    """Build the same model design for one A/B/C/D configuration."""

    configuration = configuration.upper()

    if configuration not in CONFIGURATIONS:
        raise ValueError(
            f"Unknown configuration: {configuration}."
        )

    num_channels = CONFIGURATIONS[configuration]["num_channels"]

    return DiscussionIntensityTSMixer(
        num_input_channels=num_channels
    )


def run_shape_test() -> None:
    """Test the model with real samples from every configuration."""

    from forecasting_model.data import load_split

    torch.manual_seed(42)

    print("Testing PatchTSMixer input/output compatibility\n")

    for configuration in CONFIGURATIONS:
        x, _ = load_split(configuration, "train")

        sample = torch.from_numpy(x[:4])

        model = build_model(configuration)
        model.eval()

        with torch.no_grad():
            predictions = model(sample)

        parameter_count = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        print(
            f"{configuration}: "
            f"input={tuple(sample.shape)}, "
            f"output={tuple(predictions.shape)}, "
            f"parameters={parameter_count:,}"
        )

    print("\nAll PatchTSMixer shape tests passed.")


if __name__ == "__main__":
    run_shape_test()