import inspect
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


# ==============================================================================
# STAGE 1: 10 ATTENTION MECHANISMS (Applied to Encoder Skip Features e1..e5)
# ==============================================================================

class SEBlock(nn.Module):
    """1. Squeeze-and-Excitation (CVPR 2018)"""
    def __init__(self, ch, reduction=16):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ECABlock(nn.Module):
    """2. Efficient Channel Attention (CVPR 2020)"""
    def __init__(self, ch, gamma=2, b=1):
        super().__init__()
        k = int(abs((math.log2(ch) + b) / gamma))
        k = k if k % 2 == 1 else k + 1
        k = max(3, k)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x):
        y = x.mean(dim=(2, 3))
        y = self.conv(y.unsqueeze(1)).squeeze(1)
        return x * torch.sigmoid(y).unsqueeze(-1).unsqueeze(-1)


class CBAMBlock(nn.Module):
    """3. Convolutional Block Attention Module (ECCV 2018)"""
    def __init__(self, ch, reduction=16, kernel_size=7):
        super().__init__()
        mid = max(8, ch // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_out = self.mlp(F.adaptive_max_pool2d(x, 1))
        x = x * torch.sigmoid(avg_out + max_out)
        sp = torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], dim=1)
        return x * torch.sigmoid(self.spatial(sp))


class scSEBlock(nn.Module):
    """4. Concurrent Spatial & Channel SE (MICCAI 2018)"""
    def __init__(self, ch, reduction=16):
        super().__init__()
        mid = max(8, ch // reduction)
        self.cSE = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid(),
        )
        self.sSE = nn.Sequential(nn.Conv2d(ch, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.cSE(x) + x * self.sSE(x)


class CoordAttBlock(nn.Module):
    """5. Coordinate Attention (CVPR 2021)"""
    def __init__(self, ch, reduction=16):
        super().__init__()
        mid = max(8, ch // reduction)
        self.conv1 = nn.Conv2d(ch, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv_h = nn.Conv2d(mid, ch, 1)
        self.conv_w = nn.Conv2d(mid, ch, 1)

    def forward(self, x):
        _, _, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        y = F.hardswish(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)
        return x * torch.sigmoid(self.conv_h(y_h)) * torch.sigmoid(self.conv_w(y_w))


class SimAMBlock(nn.Module):
    """6. SimAM (ICML 2021) — Parameter-free 3D energy attention."""
    def __init__(self, ch=None, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = e_lambda

    def forward(self, x):
        xf = x.float()
        _, _, h, w = xf.shape
        n = max(h * w - 1, 1)
        d = (xf - xf.mean(dim=(2, 3), keepdim=True)).pow(2)
        v = d.sum(dim=(2, 3), keepdim=True) / n
        e_inv = d / (4 * (v + self.e_lambda)) + 0.5
        return x * torch.sigmoid(e_inv).to(x.dtype)


class BAMBlock(nn.Module):
    """7. Bottleneck Attention Module (BMVC 2018)"""
    def __init__(self, ch, reduction=16, dilation=4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1),
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, 1, 1),
        )

    def forward(self, x):
        att = torch.sigmoid(self.channel_att(x) + self.spatial_att(x))
        return x * (1.0 + att)


class _TripletBranch(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(1),
        )

    def forward(self, x):
        z = torch.cat([x.max(1, keepdim=True)[0], x.mean(1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.conv(z))


class TripletAttentionBlock(nn.Module):
    """8. Triplet Attention (WACV 2021)"""
    def __init__(self, ch=None):
        super().__init__()
        self.ch_branch = _TripletBranch()
        self.cw_branch = _TripletBranch()
        self.hw_branch = _TripletBranch()

    def forward(self, x):
        b1 = self.ch_branch(x.permute(0, 2, 1, 3).contiguous()).permute(0, 2, 1, 3)
        b2 = self.cw_branch(x.permute(0, 3, 2, 1).contiguous()).permute(0, 3, 2, 1)
        b3 = self.hw_branch(x)
        return (b1 + b2 + b3) / 3.0


class GCTBlock(nn.Module):
    """9. Gated Channel Transformation (CVPR 2020)"""
    def __init__(self, ch, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1, ch, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, ch, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def forward(self, x):
        xf = x.float()
        emb = (xf.pow(2).sum((2, 3), keepdim=True) + self.eps).pow(0.5) * self.alpha.float()
        norm = self.gamma.float() / (emb.pow(2).mean(dim=1, keepdim=True) + self.eps).pow(0.5)
        gate = 1.0 + torch.tanh(emb * norm + self.beta.float())
        return x * gate.to(x.dtype)


class EMABlock(nn.Module):
    """10. Efficient Multi-Scale Attention (ICASSP 2023)"""
    def __init__(self, ch, groups=8):
        super().__init__()
        self.groups = min(groups, ch)
        cg = ch // self.groups
        self.gn = nn.GroupNorm(cg, cg)
        self.conv1x1 = nn.Conv2d(cg, cg, 1)
        self.conv3x3 = nn.Conv2d(cg, cg, 3, padding=1)

    def forward(self, x):
        b, c, h, w = x.shape
        g = self.groups
        cg = c // g
        gx = x.reshape(b * g, cg, h, w)

        xh = gx.mean(dim=3, keepdim=True)
        xw = gx.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([xh, xw], dim=2))
        xh, xw = torch.split(hw, [h, w], dim=2)

        x1 = self.gn(gx * torch.sigmoid(xh) * torch.sigmoid(xw.permute(0, 1, 3, 2)))
        x2 = self.conv3x3(gx)

        w1 = F.softmax(x1.mean((2, 3)), dim=-1).unsqueeze(1)
        w2 = F.softmax(x2.mean((2, 3)), dim=-1).unsqueeze(1)
        attn = (
            torch.bmm(w1, x2.reshape(b * g, cg, h * w))
            + torch.bmm(w2, x1.reshape(b * g, cg, h * w))
        ).reshape(b * g, 1, h, w)
        return (gx * torch.sigmoid(attn)).reshape(b, c, h, w)


ATTENTION_REGISTRY = {
    "se": SEBlock,
    "eca": ECABlock,
    "cbam": CBAMBlock,
    "scse": scSEBlock,
    "coordatt": CoordAttBlock,
    "simam": SimAMBlock,
    "bam": BAMBlock,
    "triplet": TripletAttentionBlock,
    "gct": GCTBlock,
    "ema": EMABlock,
}


# ==============================================================================
# STAGE 2: 4 GLOBAL CONTEXT / MULTI-SCALE MODULES (ASPP, FPN, ViT, 2D-SSM)
# ==============================================================================

class ASPPBottleneck(nn.Module):
    """11. Atrous Spatial Pyramid Pooling on bottleneck e5."""
    def __init__(self, ch=512, mid=128):
        super().__init__()
        self.b0 = nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.b1 = nn.Sequential(nn.Conv2d(ch, mid, 3, padding=3, dilation=3, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(ch, mid, 3, padding=6, dilation=6, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(ch, mid, 3, padding=9, dilation=9, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.proj = nn.Sequential(nn.Conv2d(mid * 5, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))

    def forward(self, x):
        h, w = x.shape[2:]
        gp = F.interpolate(self.pool(x), size=(h, w), mode="bilinear", align_corners=False)
        out = self.proj(torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x), gp], dim=1))
        return x + out


class FPNNeck(nn.Module):
    """12. Top-Down Feature Pyramid Neck fusing e2..e5."""
    def __init__(self, channels_list=(64, 128, 256, 512), fpn_dim=128):
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(c, fpn_dim, 1, bias=False) for c in channels_list])
        self.smooths = nn.ModuleList([
            nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fpn_dim), nn.ReLU(inplace=True))
            for _ in channels_list
        ])
        self.projs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(fpn_dim, c, 1, bias=False), nn.BatchNorm2d(c))
            for c in channels_list
        ])

    def forward(self, feats_2_to_5):
        lats = [lat(f) for lat, f in zip(self.laterals, feats_2_to_5)]
        for i in range(len(lats) - 2, -1, -1):
            lats[i] = lats[i] + F.interpolate(lats[i + 1], size=lats[i].shape[2:], mode="bilinear", align_corners=False)
        return [f + proj(sm(p)) for f, proj, sm, p in zip(feats_2_to_5, self.projs, self.smooths, lats)]


class BottleneckTransformer(nn.Module):
    """13. 2-Layer ViT/MHSA Bottleneck on e5 with 2D sin-cos PE."""
    def __init__(self, ch=512, d_model=256, nhead=8, num_layers=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.in_proj = nn.Conv2d(ch, d_model, 1, bias=False)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out_proj = nn.Sequential(nn.Conv2d(d_model, ch, 1, bias=False), nn.BatchNorm2d(ch))

    def _sincos_2d(self, h, w, device, dtype):
        half = self.d_model // 2
        omega = torch.arange(half // 2, device=device, dtype=torch.float32) / (half // 2)
        omega = 1.0 / (10000 ** omega)
        gy, gx = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        ey = torch.cat([torch.sin(gy.reshape(-1, 1) * omega), torch.cos(gy.reshape(-1, 1) * omega)], dim=-1)
        ex = torch.cat([torch.sin(gx.reshape(-1, 1) * omega), torch.cos(gx.reshape(-1, 1) * omega)], dim=-1)
        return torch.cat([ey, ex], dim=-1).unsqueeze(0).to(dtype)

    def forward(self, x):
        b, _, h, w = x.shape
        z = self.in_proj(x).flatten(2).transpose(1, 2)
        z = self.encoder(z + self._sincos_2d(h, w, x.device, z.dtype))
        z = z.transpose(1, 2).reshape(b, self.d_model, h, w)
        return x + self.out_proj(z)


class _BiSelectiveScan1D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dt_proj = nn.Conv1d(dim, dim * 2, 1)
        self.in_gate = nn.Conv1d(dim, dim * 2, 1)

    def _scan(self, x, decay, gate, reverse=False):
        L = x.shape[-1]
        h = torch.zeros_like(x[:, :, 0])
        outs = []
        steps = range(L - 1, -1, -1) if reverse else range(L)
        for t in steps:
            h = decay[:, :, t] * h + gate[:, :, t] * x[:, :, t]
            outs.append(h)
        if reverse:
            outs.reverse()
        return torch.stack(outs, dim=-1)

    def forward(self, x):
        d_f, d_b = torch.sigmoid(self.dt_proj(x)).chunk(2, dim=1)
        g_f, g_b = torch.sigmoid(self.in_gate(x)).chunk(2, dim=1)
        return self._scan(x, d_f, g_f, False) + self._scan(x, d_b, g_b, True)


class Bottleneck2DSSM(nn.Module):
    """14. Mamba-style 2D Selective State-Space Bottleneck."""
    def __init__(self, ch=512, d_model=256):
        super().__init__()
        self.in_proj = nn.Conv2d(ch, d_model * 2, 1, bias=False)
        self.dw_conv = nn.Conv2d(d_model, d_model, 3, padding=1, groups=d_model, bias=False)
        self.h_scan = _BiSelectiveScan1D(d_model)
        self.v_scan = _BiSelectiveScan1D(d_model)
        self.norm = nn.GroupNorm(16, d_model)
        self.out_proj = nn.Sequential(nn.Conv2d(d_model, ch, 1, bias=False), nn.BatchNorm2d(ch))

    def forward(self, x):
        b, _, h, w = x.shape
        u, z = self.in_proj(x).chunk(2, dim=1)
        u = F.silu(self.dw_conv(u))
        d = u.shape[1]

        uh = u.permute(0, 2, 1, 3).reshape(b * h, d, w)
        uh = self.h_scan(uh).reshape(b, h, d, w).permute(0, 2, 1, 3)

        uv = uh.permute(0, 3, 1, 2).reshape(b * w, d, h)
        uv = self.v_scan(uv).reshape(b, w, d, h).permute(0, 2, 3, 1)

        out = self.norm(uv) * F.silu(z)
        return x + self.out_proj(out)


# ==============================================================================
# UNIFIED ENHANCED UNET++ WRAPPER (Covers Exp 00 through Exp 15)
# ==============================================================================

class EnhancedUNetPP(nn.Module):
    def __init__(self, in_channels=15, classes=1, attention_type=None, context_type=None):
        super().__init__()
        self.base = smp.UnetPlusPlus(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=in_channels,
            classes=classes,
        )
        sig = inspect.signature(self.base.decoder.forward)
        self._decoder_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )

        enc_channels = list(self.base.encoder.out_channels)
        self.attention_type = attention_type
        self.context_type = context_type

        if attention_type is not None:
            att_cls = ATTENTION_REGISTRY[attention_type]
            self.att_modules = nn.ModuleList([att_cls(c) for c in enc_channels[1:]])
        else:
            self.att_modules = None

        if context_type == "aspp":
            self.context_module = ASPPBottleneck(enc_channels[-1])
        elif context_type == "fpn":
            self.context_module = FPNNeck(enc_channels[2:])
        elif context_type == "vit":
            self.context_module = BottleneckTransformer(enc_channels[-1])
        elif context_type == "ssm":
            self.context_module = Bottleneck2DSSM(enc_channels[-1])
        elif context_type is None:
            self.context_module = None
        else:
            raise ValueError(f"Unknown context_type: {context_type}")

    def forward(self, x):
        features = list(self.base.encoder(x))

        if self.att_modules is not None:
            for idx, att in enumerate(self.att_modules, start=1):
                features[idx] = att(features[idx])

        if self.context_module is not None:
            if self.context_type == "fpn":
                features[2:] = self.context_module(features[2:])
            else:
                features[-1] = self.context_module(features[-1])

        dec_out = self.base.decoder(*features) if self._decoder_varargs else self.base.decoder(features)
        return self.base.segmentation_head(dec_out)


EXPERIMENTS = {
    "exp00_unetpp_baseline": (None, None),
    "exp01_unetpp_se":       ("se", None),
    "exp02_unetpp_eca":      ("eca", None),
    "exp03_unetpp_cbam":     ("cbam", None),
    "exp04_unetpp_scse":     ("scse", None),
    "exp05_unetpp_coordatt": ("coordatt", None),
    "exp06_unetpp_simam":    ("simam", None),
    "exp07_unetpp_bam":      ("bam", None),
    "exp08_unetpp_triplet":  ("triplet", None),
    "exp09_unetpp_gct":      ("gct", None),
    "exp10_unetpp_ema":      ("ema", None),
    "exp11_unetpp_aspp":     (None, "aspp"),
    "exp12_unetpp_fpn":      (None, "fpn"),
    "exp13_unetpp_vit":      (None, "vit"),
    "exp14_unetpp_ssm":      (None, "ssm"),
    # After Stage 1 & 2 finish, update these two winners and run exp15:
    "exp15_proposed_hybrid": ("coordatt", "ssm"),
}


def build_experiment_model(exp_name, in_channels=15):
    if exp_name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment name: {exp_name}")
    att, ctx = EXPERIMENTS[exp_name]
    return EnhancedUNetPP(in_channels=in_channels, classes=1, attention_type=att, context_type=ctx)