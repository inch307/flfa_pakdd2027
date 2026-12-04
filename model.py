from torch import nn
from torch.nn import functional as F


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
