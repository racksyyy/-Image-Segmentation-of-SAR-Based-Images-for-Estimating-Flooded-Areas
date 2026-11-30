import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

# ==========================================
# 1. DeepLab v3+ (UNCHANGED)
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
    """ResNet basic block for encoder (adapted from ResNet-34)."""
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
    """
    Full BASNet from CVPR 2019 paper:
    'BASNet: Boundary-Aware Salient Object Detection'
    
    Architecture:
      - Encoder: ResNet-34 adapted (input conv stride=1, no maxpool, 6 stages)
      - Bridge: 3 dilated conv layers (dilation=2, 512 filters)
      - Decoder: 6 stages, each with deep supervision (side outputs)
      - Residual Refinement Module (RRM): refines coarse prediction
    """
    def __init__(self, in_channels=15, classes=1):
        super().__init__()
        self.in_channels = in_channels
        self.classes = classes

        # ----- Input convolution (stride=1, no pooling — per paper) -----
        self.input_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # ----- Encoder: adapted ResNet-34 (6 stages) -----
        # Stage 1: 3 blocks, 64 ch, stride 1
        self.encoder1 = self._make_layer(64, 64, 3, stride=1)
        # Stage 2: 4 blocks, 128 ch, stride 2
        self.encoder2 = self._make_layer(64, 128, 4, stride=2)
        # Stage 3: 6 blocks, 256 ch, stride 2
        self.encoder3 = self._make_layer(128, 256, 6, stride=2)
        # Stage 4: 3 blocks, 512 ch, stride 2
        self.encoder4 = self._make_layer(256, 512, 3, stride=2)
        # Stage 5: 3 blocks, 512 ch, stride 2 (extra stages per paper)
        self.encoder5 = self._make_layer(512, 512, 3, stride=2)
        # Stage 6: 3 blocks, 512 ch, stride 2
        self.encoder6 = self._make_layer(512, 512, 3, stride=2)

        # ----- Bridge: 3 dilated convs (dilation=2, 512 filters) -----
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

        # ----- Decoder stages (symmetric to encoder) -----
        # Each decoder stage: concat(upsampled prev, encoder skip) -> 3 convs
        self.decoder6 = self._make_decoder_stage(512, 512)
        self.decoder5 = self._make_decoder_stage(512, 512)
        self.decoder4 = self._make_decoder_stage(512, 256)
        self.decoder3 = self._make_decoder_stage(256, 128)
        self.decoder2 = self._make_decoder_stage(128, 64)
        self.decoder1 = self._make_decoder_stage(64, 64)

        # ----- Side outputs (deep supervision) -----
        # Each side output: 3x3 conv -> bilinear upsample -> sigmoid
        self.side_bridge = nn.Conv2d(512, classes, 3, 1, 1)
        self.side6 = nn.Conv2d(512, classes, 3, 1, 1)
        self.side5 = nn.Conv2d(512, classes, 3, 1, 1)
        self.side4 = nn.Conv2d(256, classes, 3, 1, 1)
        self.side3 = nn.Conv2d(128, classes, 3, 1, 1)
        self.side2 = nn.Conv2d(64, classes, 3, 1, 1)
        self.side1 = nn.Conv2d(64, classes, 3, 1, 1)

        # ----- Residual Refinement Module (RRM) -----
        # Per paper: refines coarse map by learning residuals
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
        """Decoder stage: 3 conv layers after concatenation."""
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
        """Upsample x to match y's spatial size, then add."""
        _, _, H, W = y.shape
        return F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False) + y

    def forward(self, x):
        input_size = x.shape[2:]

        # ----- Encoder -----
        x0 = self.input_conv(x)          # (B, 64, H, W)
        e1 = self.encoder1(x0)           # (B, 64, H, W)
        e2 = self.encoder2(e1)           # (B, 128, H/2, W/2)
        e3 = self.encoder3(e2)           # (B, 256, H/4, W/4)
        e4 = self.encoder4(e3)           # (B, 512, H/8, W/8)
        e5 = self.encoder5(e4)           # (B, 512, H/16, W/16)
        e6 = self.encoder6(e5)           # (B, 512, H/32, W/32)

        # ----- Bridge -----
        bridge = self.bridge(e6)         # (B, 512, H/32, W/32)

        # ----- Decoder with skip connections -----
        d6 = self.decoder6(bridge)       # (B, 512, H/32, W/32)
        d5 = self.decoder5(self._upsample_add(d6, e5))   # (B, 512, H/16, W/16)
        d4 = self.decoder4(self._upsample_add(d5, e4))   # (B, 256, H/8, W/8)
        d3 = self.decoder3(self._upsample_add(d4, e3))   # (B, 128, H/4, W/4)
        d2 = self.decoder2(self._upsample_add(d3, e2))   # (B, 64, H/2, W/2)
        d1 = self.decoder1(self._upsample_add(d2, e1))   # (B, 64, H, W)

        # ----- Side outputs (deep supervision) -----
        # Collect all side predictions (upsampled to input size)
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

        # Final coarse prediction = last side output (d1 level, full resolution)
        coarse = side_outputs[-1]  # (B, 1, H, W)

        # ----- Residual Refinement Module -----
        residual = self.rrm(coarse)
        refined = coarse + residual

        # In training: return all side outputs for hybrid loss (paper uses deep supervision)
        # In eval/inference: return final refined output only (and coarse for loss computation)
        if self.training:
            # Return: (refined, side_outputs) — training loop can use refined + deep supervision
            return refined, side_outputs
        else:
            # Inference: return final refined map
            return refined, refined


# ==========================================
# 3. U-Net++ (UNCHANGED)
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