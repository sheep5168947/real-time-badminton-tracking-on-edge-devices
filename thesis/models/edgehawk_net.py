# -*- coding: utf-8 -*-
"""
EdgeHawkNet: Maxwell-Optimized Motion-Aware Lightweight UNet for 10W Jetson Nano Real-Time Tracking.

Key design principles:
1. 11-channel motion-aware input: 3 RGB frames [f_{t-1}, f_t, f_{t+1}] (9 ch)
   + 2 normalized grayscale frame differences [|g_t - g_{t-1}|, |g_{t+1} - g_t|] (2 ch).
   Learns motion + appearance end-to-end without brittle hard-coded difference thresholds.
2. Standard Conv3x3 + BN + ReLU blocks (dramatically higher TensorRT FP16 efficiency on
   NVIDIA Maxwell GPUs than uncoalesced DepthwiseSeparableConv).
3. Configurable channel widths & 3- or 4-stage encoder-decoder depth for optimal
   accuracy-latency Pareto frontier at both Local ROI (128x128) and Global Radar (256x144 / 320x180).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

    def fuse(self):
        """Fuse Conv2d + BatchNorm2d into a single Conv2d(bias=True) for TRT 8.2 ONNX export."""
        if len(self.block) == 3 and isinstance(self.block[0], nn.Conv2d) and isinstance(self.block[1], nn.BatchNorm2d):
            fused = nn.utils.fusion.fuse_conv_bn_eval(self.block[0], self.block[1])
            self.block = nn.Sequential(fused, self.block[2])


def fuse_edgehawk_for_export(model):
    """Fuse all ConvBNReLU blocks in-place (on eval model) for clean TensorRT 8.2 ONNX import."""
    model.eval()
    for m in model.modules():
        if isinstance(m, ConvBNReLU):
            m.fuse()
    return model


class EdgeHawkUNet(nn.Module):
    """
    Lightweight 3-stage or 4-stage Standard-Conv UNet with 11-channel motion-aware input.
    Outputs raw logits when return_logits=True (for numerically stable WBCE/Focal training),
    or sigmoid probabilities [0, 1] for ONNX/TensorRT deployment.
    """

    def __init__(self, in_channels=11, channels=(16, 32, 64, 128), double_deep=True, return_logits=False):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.return_logits = return_logits

        # Stage 1 (full res): 1 conv keeps memory bandwidth low at high spatial resolution
        self.enc1 = ConvBNReLU(in_channels, c1)
        self.pool1 = nn.MaxPool2d(2)

        # Stage 2 (1/2 res)
        if double_deep:
            self.enc2 = nn.Sequential(ConvBNReLU(c1, c2), ConvBNReLU(c2, c2))
        else:
            self.enc2 = ConvBNReLU(c1, c2)
        self.pool2 = nn.MaxPool2d(2)

        # Stage 3 (1/4 res)
        if double_deep:
            self.enc3 = nn.Sequential(ConvBNReLU(c2, c3), ConvBNReLU(c3, c3))
        else:
            self.enc3 = ConvBNReLU(c2, c3)
        self.pool3 = nn.MaxPool2d(2)

        # Bottleneck (1/8 res): wide receptive field
        self.bottleneck = nn.Sequential(ConvBNReLU(c3, c4), ConvBNReLU(c4, c4))

        # Decoder
        self.up = nn.UpsamplingNearest2d(scale_factor=2)
        self.dec3 = ConvBNReLU(c4 + c3, c3)
        self.dec2 = ConvBNReLU(c3 + c2, c2)
        self.dec1 = ConvBNReLU(c2 + c1, c1)
        self.head = nn.Conv2d(c1, 1, kernel_size=1)
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.dec3(torch.cat([self.up(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))

        logits = self.head(d1)
        if self.return_logits:
            return logits
        return torch.sigmoid(logits)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def export_edgehawk_onnx(model, output_path, height, width, in_channels=11, opset_version=12):
    """
    Export EdgeHawkUNet to TensorRT 8.2 (Jetson Nano) compatible ONNX:
      1. Deep-copy and fuse Conv2d+BatchNorm2d blocks (avoids non-initializer Constant bias).
      2. Export with legacy TorchScript ONNX exporter (dynamo=False).
      3. Inline any Identity nodes aliasing initializers (prevents TRT 8.2 importConv failure).
    """
    import copy
    import onnx

    m = copy.deepcopy(model).cpu().eval()
    m.return_logits = False
    fuse_edgehawk_for_export(m)
    dummy = torch.randn(1, in_channels, height, width)
    torch.onnx.export(
        m,
        dummy,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
        input_names=["input"],
        output_names=["output"],
    )

    proto = onnx.load(output_path)
    init_names = {t.name for t in proto.graph.initializer}
    alias_map = {}
    kept_nodes = []
    for node in proto.graph.node:
        if node.op_type == "Identity" and len(node.input) == 1 and node.input[0] in init_names:
            alias_map[node.output[0]] = node.input[0]
            continue
        kept_nodes.append(node)
    if alias_map:
        for node in kept_nodes:
            for idx, inp in enumerate(node.input):
                if inp in alias_map:
                    node.input[idx] = alias_map[inp]
        del proto.graph.node[:]
        proto.graph.node.extend(kept_nodes)
        onnx.save(proto, output_path)
    return output_path
