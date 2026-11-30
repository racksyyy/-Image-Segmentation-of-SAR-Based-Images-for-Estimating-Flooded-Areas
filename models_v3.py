import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

# ==========================================
# 1. DeepLab v3+
# ==========================================
def get_deeplabv3(in_channels=15, encoder_name="resnet34"):
    return smp.DeepLabV3Plus(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=in_channels,
        classes=1
    )

# ==========================================
# 2. Full BASNet (CVPR 2019 paper implementation)
# ==========================================
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class BASNet(nn.Module):
    def __init__(self, in_channels=15, classes=1):
        super().__init__()
        self.in_channels = in_channels
        self.classes = classes

        self.input_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.encoder1 = self._make_layer(64, 64, 3, stride=1)
        self.encoder2 = self._make_layer(64, 128, 4, stride=2)
        self.encoder3 = self._make_layer(128, 256, 6, stride=2)
        self.encoder4 = self._make_layer(256, 512, 3, stride=2)
        self.encoder5 = self._make_layer(512, 512, 3, stride=2)
        self.encoder6 = self._make_layer(512, 512, 3, stride=2)

        self.bridge = nn.Sequential(
            nn.Conv2d(512, 512, 3, 1, 2, dilation=2, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 2, dilation=2, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 2, dilation=2, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.decoder6 = self._make_decoder_stage(512, 512)
        self.decoder5 = self._make_decoder_stage(512, 512)
        self.decoder4 = self._make_decoder_stage(512, 256)
        self.decoder3 = self._make_decoder_stage(256, 128)
        self.decoder2 = self._make_decoder_stage(128, 64)
        self.decoder1 = self._make_decoder_stage(64, 64)

        self.side_bridge = nn.Conv2d(512, classes, 3, 1, 1)
        self.side6 = nn.Conv2d(512, classes, 3, 1, 1)
        self.side5 = nn.Conv2d(512, classes, 3, 1, 1)
        self.side4 = nn.Conv2d(256, classes, 3, 1, 1)
        self.side3 = nn.Conv2d(128, classes, 3, 1, 1)
        self.side2 = nn.Conv2d(64, classes, 3, 1, 1)
        self.side1 = nn.Conv2d(64, classes, 3, 1, 1)

        self.rrm = nn.Sequential(
            nn.Conv2d(classes, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, classes, 3, 1, 1),
        )

        self._init_weights()

    def _make_layer(self, in_ch, out_ch, blocks, stride):
        layers = [BasicBlock(in_ch, out_ch, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_ch, out_ch, 1))
        return nn.Sequential(*layers)

    def _make_decoder_stage(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _upsample_add(self, x, y):
        _, _, H, W = y.shape
        return F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False) + y

    def forward(self, x):
        input_size = x.shape[2:]

        x0 = self.input_conv(x)
        e1 = self.encoder1(x0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        e5 = self.encoder5(e4)
        e6 = self.encoder6(e5)

        bridge = self.bridge(e6)

        d6 = self.decoder6(bridge)
        d5 = self.decoder5(self._upsample_add(d6, e5))
        d4 = self.decoder4(self._upsample_add(d5, e4))
        d3 = self.decoder3(self._upsample_add(d4, e3))
        d2 = self.decoder2(self._upsample_add(d3, e2))
        d1 = self.decoder1(self._upsample_add(d2, e1))

        side_outputs = []
        for side_conv, feat in [
            (self.side_bridge, bridge),
            (self.side6, d6),
            (self.side5, d5),
            (self.side4, d4),
            (self.side3, d3),
            (self.side2, d2),
            (self.side1, d1),
        ]:
            pred = side_conv(feat)
            pred = F.interpolate(pred, size=input_size, mode='bilinear', align_corners=False)
            side_outputs.append(pred)

        coarse = side_outputs[-1]
        residual = self.rrm(coarse)
        refined = coarse + residual

        if self.training:
            return refined, side_outputs
        else:
            return refined, refined

# ==========================================
# 3. U-Net++ 
# ==========================================
class UNetPP(nn.Module):
    def __init__(self, in_channels=15, classes=1):
        super(UNetPP, self).__init__()
        self.model = smp.UnetPlusPlus(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=in_channels,
            classes=classes
        )

    def forward(self, x):
        out = self.model(x)
        return out, out