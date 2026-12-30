"""Small trainable models for the prospective Phase 27 TAVCI study."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import torch
from torch import nn


DEGRADATION_CLASSES = ("clean", "noisy", "low_light", "blurred", "low_contrast")
ENHANCEMENTS = ("denoising", "sharpening", "brightness_contrast", "gamma")


@dataclass(frozen=True)
class DACNNConfig:
    image_channels: int = 3
    widths: tuple[int, ...] = (24, 40, 64, 96)
    dropout: float = 0.20
    degradation_classes: int = len(DEGRADATION_CLASSES)
    enhancement_outputs: int = len(ENHANCEMENTS)
    hybrid_statistics: bool = False
    statistics_hidden_dim: int = 32
    backbone_kind: str = "cnn"
    pretrained_model_id: str = "openai/clip-vit-base-patch32"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, pool: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DACNN(nn.Module):
    """Four-block CNN with degradation, severity, and measured-benefit heads.

    Benefit outputs are unconstrained deltas in [-1, 1] after training. A label
    is the mean of measured object-F1 and CLIP-score changes from the degraded
    input; missing benefit labels are masked in the loss.
    """

    model_kind = "da_cnn"

    def __init__(self, config: DACNNConfig | Mapping[str, Any] | None = None) -> None:
        super().__init__()
        if config is None:
            config = DACNNConfig()
        elif isinstance(config, Mapping):
            config = DACNNConfig(**dict(config))
        self.config = config
        if config.backbone_kind == "clip_vit_b32":
            from transformers import CLIPVisionModel
            self.backbone = CLIPVisionModel.from_pretrained(config.pretrained_model_id, local_files_only=True)
            vision_core = getattr(self.backbone, "vision_model", self.backbone)
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            for layer in vision_core.encoder.layers[-2:]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True
            for parameter in vision_core.post_layernorm.parameters():
                parameter.requires_grad = True
            channels = int(self.backbone.config.hidden_size)
        elif config.backbone_kind == "cnn":
            widths = tuple(int(x) for x in config.widths)
            if len(widths) not in (4, 5):
                raise ValueError("DA-CNN must have four or five convolution blocks")
            blocks: list[nn.Module] = []
            channels = config.image_channels
            for index, width in enumerate(widths):
                blocks.append(ConvBlock(channels, width, pool=index < len(widths) - 1))
                channels = width
            self.backbone = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        else:
            raise ValueError(f"unsupported DA-CNN backbone_kind: {config.backbone_kind!r}")
        self.statistics_branch = None
        head_width = channels
        if config.hybrid_statistics:
            if config.statistics_hidden_dim < 8:
                raise ValueError("statistics_hidden_dim must be at least 8")
            self.statistics_branch = nn.Sequential(
                nn.Linear(14, config.statistics_hidden_dim), nn.ReLU(inplace=True),
                nn.Dropout(config.dropout),
                nn.Linear(config.statistics_hidden_dim, config.statistics_hidden_dim),
                nn.ReLU(inplace=True))
            head_width += config.statistics_hidden_dim
        self.shared_dropout = nn.Dropout(config.dropout)
        self.degradation_head = nn.Linear(head_width, config.degradation_classes)
        self.severity_head = nn.Linear(head_width, 1)
        self.benefit_head = nn.Linear(head_width, config.enhancement_outputs)

    @staticmethod
    def image_statistics(images: torch.Tensor) -> torch.Tensor:
        """Fourteen fixed, differentiable image statistics for the hybrid branch."""
        x = ((images.float() + 1.0) * 0.5).clamp(0.0, 1.0)
        means = x.mean(dim=(2, 3))
        stds = x.std(dim=(2, 3), unbiased=False)
        gray = (x[:, :1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114)
        gray_mean = gray.mean(dim=(2, 3))
        gray_std = gray.std(dim=(2, 3), unbiased=False)
        gray_min = gray.amin(dim=(2, 3))
        gray_max = gray.amax(dim=(2, 3))
        laplace_kernel = x.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
        laplace = torch.nn.functional.conv2d(gray, laplace_kernel.view(1, 1, 3, 3), padding=1)
        laplace_std = laplace.std(dim=(2, 3), unbiased=False)
        dx = gray[:, :, :, 1:] - gray[:, :, :, :-1]
        dy = gray[:, :, 1:, :] - gray[:, :, :-1, :]
        gradient = (dx.square().mean(dim=(2, 3)) + dy.square().mean(dim=(2, 3))).sqrt()
        saturation = x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values
        saturation_mean = saturation.mean(dim=(2, 3))
        dark_fraction = (gray < 0.15).float().mean(dim=(2, 3))
        return torch.cat((means, stds, gray_mean, gray_std, gray_min, gray_max,
                          laplace_std, gradient, saturation_mean, dark_fraction), dim=1)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.config.backbone_kind == "clip_vit_b32":
            x = ((images.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            mean = x.new_tensor((0.48145466, 0.4578275, 0.40821073)).view(1, 3, 1, 1)
            std = x.new_tensor((0.26862954, 0.26130258, 0.27577711)).view(1, 3, 1, 1)
            features = self.backbone(pixel_values=(x - mean) / std).pooler_output
        else:
            features = self.backbone(images)
        if self.statistics_branch is not None:
            features = torch.cat((features, self.statistics_branch(self.image_statistics(images))), dim=1)
        features = self.shared_dropout(features)
        return {
            "degradation_logits": self.degradation_head(features),
            "severity": torch.sigmoid(self.severity_head(features)).squeeze(-1),
            "enhancement_benefit": torch.tanh(self.benefit_head(features)),
        }


@dataclass(frozen=True)
class CRNConfig:
    input_dim: int
    hidden_dims: tuple[int, ...] = (64, 32)
    dropout: float = 0.20
    batch_norm: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CRN(nn.Module):
    """MLP returning one raw logit per claim; calibration is stored separately."""

    model_kind = "claim_reliability_network"

    def __init__(self, config: CRNConfig | Mapping[str, Any]) -> None:
        super().__init__()
        if isinstance(config, Mapping):
            config = CRNConfig(**dict(config))
        if config.input_dim <= 0 or not config.hidden_dims:
            raise ValueError("CRN input_dim and hidden_dims must be positive")
        self.config = config
        layers: list[nn.Module] = []
        width = config.input_dim
        for hidden in config.hidden_dims:
            layers.append(nn.Linear(width, hidden))
            if config.batch_norm:
                layers.append(nn.BatchNorm1d(hidden))
            layers.extend((nn.ReLU(inplace=True), nn.Dropout(config.dropout)))
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def recommended_transformations(benefits: Mapping[str, float], *, threshold: float = 0.0) -> list[str]:
    """Return learned candidates; an empty list explicitly means no enhancement."""
    pairs = [(str(name), float(value)) for name, value in benefits.items() if name in ENHANCEMENTS]
    return [name for name, value in pairs if value > threshold]
