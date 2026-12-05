from torch import nn
from torch.nn import functional as F
from torchvision.models import shufflenet_v2_x1_0
from torchvision.models.resnet import Bottleneck


class LinearBottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion):
        super().__init__()
        hidden = in_channels * expansion
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, hidden, 3, stride=stride, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = stride == 1 and in_channels == out_channels

    def forward(self, x):
        residual = self.residual(x)
        if self.skip:
            residual += x
        return residual


def stage(count, in_channels, out_channels, stride):
    return nn.Sequential(
        LinearBottleneck(in_channels, out_channels, stride, 6),
        *(LinearBottleneck(out_channels, out_channels, 1, 6) for _ in range(count - 1)),
    )


class MobileNetV2(nn.Module):
    def __init__(self, in_channels, num_classes, initialize=True):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(in_channels, 32, 1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        self.stage1 = LinearBottleneck(32, 16, 1, 1)
        self.stage2 = stage(2, 16, 24, 2)
        self.stage3 = stage(3, 24, 32, 2)
        self.stage4 = stage(4, 32, 64, 2)
        self.stage5 = stage(3, 64, 96, 1)
        self.stage6 = stage(3, 96, 160, 1)
        self.stage7 = LinearBottleneck(160, 320, 1, 6)
        self.conv1 = nn.Sequential(
            nn.Conv2d(320, 1280, 1, bias=False),
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True),
        )
        self.classifier = nn.Linear(1280, num_classes)
        if initialize:
            for layer in self.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
                elif isinstance(layer, nn.Linear):
                    nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="linear")
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.pre(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.stage7(x)
        x = self.conv1(x)
        features = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return features, self.classifier(features)


class ResNet50(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        previous = 64
        for index, (width, count) in enumerate(zip((64, 128, 256, 512), (3, 4, 6, 3)), 1):
            stride = 1 if index == 1 else 2
            output = width * Bottleneck.expansion
            projection = nn.Sequential(
                nn.Conv2d(previous, output, 1, stride=stride, bias=False),
                nn.BatchNorm2d(output),
            )
            self.add_module(f"layer{index}", nn.Sequential(
                Bottleneck(previous, width, stride=stride, downsample=projection),
                *(Bottleneck(output, width) for _ in range(count - 1)),
            ))
            previous = output
        self.fc = nn.Linear(previous, num_classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="linear")
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        features = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return features, self.fc(features)


class EdgeModel(nn.Module):
    def __init__(self, name, in_channels, num_classes):
        super().__init__()
        if name == "shufflenet":
            self.backbone = shufflenet_v2_x1_0(weights=None)
            self.backbone.conv1[0] = nn.Conv2d(in_channels, 24, 3, padding=1, bias=False)
            width = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif name == "mobilevit":
            import timm

            self.backbone = timm.create_model(
                "mobilevit_xxs", pretrained=False, num_classes=0, in_chans=in_channels,
            )
            width = self.backbone.num_features
            stem, conv = next((key, layer) for key, layer in self.backbone.named_modules()
                              if isinstance(layer, nn.Conv2d))
            if conv.stride[0] > 1 or conv.kernel_size[0] > 3:
                self.backbone.set_submodule(stem, nn.Conv2d(
                    in_channels, conv.out_channels, 3, padding=1, bias=conv.bias is not None,
                ))
        else:
            raise ValueError(f"Unknown architecture: {name}")
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        if features.ndim == 4:
            features = F.adaptive_avg_pool2d(features, 1).flatten(1)
        return features, self.fc(features)


def build_model(name, in_channels, num_classes):
    if name == "mobilenet":
        return MobileNetV2(in_channels, num_classes)
    if name == "resnet50":
        return ResNet50(in_channels, num_classes)
    return EdgeModel(name, in_channels, num_classes)
