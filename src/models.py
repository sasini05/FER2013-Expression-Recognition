#CNN archi selected by filed (name) of config's model selection

import torch
from torch import nn
from src.config import IMAGE_SIZE, NUM_CLASSES

class FERCNN(nn.Module):
    def __init__(self, channels=(32, 64, 128), convs_per_block: int = 1, 
                 batch_norm:bool=False, conv_dropout:float=0.0, fc_units:int=256, 
                 fc_dropout: float=0.0, head: str="fc", num_classes: int=NUM_CLASSES, in_channels: int=1, image_size:int=IMAGE_SIZE):
        super().__init__()
        if head not in ("fc", "gap"):
            raise ValueError(f"Unknown head {head}. Options- fc, gap")
        layers=[]
        prev= in_channels
        for out in channels:
            for _ in range(convs_per_block):
                layers.append(nn.Conv2d(prev, out, kernel_size=3, padding=1, bias=not batch_norm))
                if batch_norm:
                    layers.append(nn.BatchNorm2d(out))
                layers.append(nn.ReLU(inplace=True))
                prev= out
            layers.append(nn.MaxPool2d(kernel_size=2))
            if conv_dropout >0:
                layers.append(nn.Dropout(conv_dropout))
        self.features = nn.Sequential(*layers)

        feature_size= image_size//(2** len(channels))
        if feature_size<1:
            raise ValueError(f"Too many conv blocks({len(channels)}) for {image_size}x{image_size} input")
        if head == "gap":
            classifier=[nn.AdaptiveAvgPool2d(1), nn.Flatten()]
            if fc_dropout>0:
                classifier.append(nn.Dropout(fc_dropout))
            classifier.append(nn.Linear(prev, num_classes))
        else:
            classifier=[nn.Flatten(), nn.Linear(prev * feature_size * feature_size, fc_units),nn.ReLU(inplace=True),]
            if fc_dropout>0:
                classifier.append(nn.Dropout(fc_dropout))
            classifier.append(nn.Linear(fc_units, num_classes))
        self.classifier=nn.Sequential(*classifier)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
            return self.classifier(self.features(x))


class FERVGG(nn.Module):
    def __init__(self, channels=(64, 128, 256, 512), convs_per_block:int=2,
                head_dropout:float=0.0, batch_norm:bool=True, head:str="gap", fc_units:int=256,
                num_classes:int=NUM_CLASSES, in_channels:int=1, image_size: int=IMAGE_SIZE):
        super().__init__()
        side= image_size//(2** len(channels))
        if side<1:
            raise ValueError(f"Too many conv blocks {(len(channels))} for {image_size}x{image_size} input")
        if head not in ("gap", "fc"):
            raise ValueError(f"Unknown head {head}. Options- gap, fc")

        layers=[]
        prev= in_channels
        for out in channels:
            for _ in range(convs_per_block):
                layers.append(nn.Conv2d(prev, out, kernel_size=3, padding=1, bias=not batch_norm))
                if batch_norm:
                    layers.append(nn.BatchNorm2d(out))
                layers.append(nn.ReLU(inplace=True))
                prev= out
            layers.append(nn.MaxPool2d(kernel_size=2))

        self.features=nn.Sequential(*layers)

        if head == "gap":
            head_layers= [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
            if head_dropout>0:
                head_layers.append(nn.Dropout(head_dropout))
            head_layers.append(nn.Linear(prev, num_classes))
        else:
            head_layers= [nn.Flatten()]
            if head_dropout>0:
                head_layers.append(nn.Dropout(head_dropout))
            head_layers += [nn.Linear(prev * side * side, fc_units), nn.ReLU(inplace=True),
                            nn.Linear(fc_units, num_classes)]
        self.classifier=nn.Sequential(*head_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


MODELS={
    "fer_cnn": (FERCNN, {"channels", "convs_per_block", "batch_norm", "conv_dropout", "fc_units", "fc_dropout", "head"}),
    "fer_vgg": (FERVGG, {"channels", "convs_per_block", "head_dropout", "batch_norm", "head", "fc_units"}),
}
MODEL_OPTIONS= MODELS["fer_cnn"][1]


def build_model(model_cfg: dict) -> nn.Module:
    name=model_cfg.get("name")
    if name not in MODELS:
        raise ValueError(f"Unknown model name {name}. Options-{sorted(MODELS)}")
    model_class, allowed = MODELS[name]
    options={key: value for key, value in model_cfg.items() if key != "name"}
    unknown= set(options) - allowed
    if unknown:
        raise ValueError (f" Unknown options {sorted(unknown)} for model {name} Allowed- {sorted(allowed)}")
    if "channels" in options:
        options["channels"] = tuple(options["channels"])
    return model_class(**options)



def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def load_model_from_checkpoint(path, device):
    ckp=torch.load(path, map_location=device, weights_only=True)
    model= build_model(ckp["model_config"]).to(device)    
    model.load_state_dict(ckp["model_state_dict"])
    model.eval()
    return model, ckp