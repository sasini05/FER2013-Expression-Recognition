import torch
from torch import nn

from src.config import IMAGE_SIZE, NUM_CLASSES


class FERCNN(nn.Module):
    """Convolutional neural network for 48x48 grayscale facial expression images.

    Architecture:
        For each entry in `channels` (one "conv block"):
            [Conv 3x3 -> (BatchNorm) -> ReLU] x convs_per_block -> MaxPool 2x2 -> (Dropout)
        Flatten -> Linear(fc_units) -> ReLU -> (Dropout) -> Linear(num_classes)

    The network outputs raw scores (logits); softmax is applied by the loss function
    during training and explicitly at prediction time.
    """

    def __init__(self, channels=(32, 64, 128), convs_per_block: int = 1, batch_norm: bool = False,
                 conv_dropout: float = 0.0, fc_units: int = 256, fc_dropout: float = 0.0,
                 num_classes: int = NUM_CLASSES, in_channels: int = 1, image_size: int = IMAGE_SIZE):
        super().__init__()

        # --- Feature extractor: convolution blocks ---
        layers = []
        previous = in_channels
        for out_channels in channels:
            for _ in range(convs_per_block):
                # Bias is unnecessary when batch norm follows (it has its own shift parameter)
                layers.append(nn.Conv2d(previous, out_channels, kernel_size=3, padding=1,
                                        bias=not batch_norm))
                if batch_norm:
                    layers.append(nn.BatchNorm2d(out_channels))
                layers.append(nn.ReLU(inplace=True))
                previous = out_channels
            layers.append(nn.MaxPool2d(kernel_size=2))     # halves height and width
            if conv_dropout > 0:
                layers.append(nn.Dropout(conv_dropout))
        self.features = nn.Sequential(*layers)

        # Spatial size after pooling, e.g. 48 -> 24 -> 12 -> 6 for three blocks
        feature_size = image_size // (2 ** len(channels))
        if feature_size < 1:
            raise ValueError(f"Too many conv blocks ({len(channels)}) for {image_size}x{image_size} input.")

        # --- Classifier: fully connected layers ---
        classifier = [
            nn.Flatten(),
            nn.Linear(previous * feature_size * feature_size, fc_units),
            nn.ReLU(inplace=True),
        ]
        if fc_dropout > 0:
            classifier.append(nn.Dropout(fc_dropout))
        classifier.append(nn.Linear(fc_units, num_classes))
        self.classifier = nn.Sequential(*classifier)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


MODEL_OPTIONS = {"channels", "convs_per_block", "batch_norm", "conv_dropout", "fc_units", "fc_dropout"}


def build_model(model_cfg: dict) -> FERCNN:
    """Create the model described by the 'model' section of a config file."""
    options = {key: value for key, value in model_cfg.items() if key != "name"}
    if model_cfg.get("name") != "fer_cnn":
        raise ValueError(f"Unknown model name '{model_cfg.get('name')}'. Only 'fer_cnn' is defined.")
    unknown = set(options) - MODEL_OPTIONS
    if unknown:
        raise ValueError(f"Unknown model option(s) {sorted(unknown)}. Allowed: {sorted(MODEL_OPTIONS)}")
    if "channels" in options:
        options["channels"] = tuple(options["channels"])
    return FERCNN(**options)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_model_from_checkpoint(checkpoint_path, device):
    """Rebuild a trained model from a best.pt checkpoint (used in Phases 4-7)."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = build_model(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint