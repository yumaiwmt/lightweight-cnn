# SPDX-License-Identifier: AGPL-3.0-only
"""YAML-native versions of this repository's M2 UIB and M4 ALDH adaptations."""

from torch import nn

from .block import C2f
from .conv import Conv, DWConv
from .head import Detect


class UIB(nn.Module):
    """ExtraDW-inspired bottleneck matching custom_modules/uib.py."""

    def __init__(self, c1, c2, shortcut=True, expand=2.0):
        super().__init__()
        hidden = int(c1 * expand)
        self.dw1 = DWConv(c1, c1, 3, act=False)
        self.expand = Conv(c1, hidden, 1)
        self.dw2 = DWConv(hidden, hidden, 3)
        self.project = Conv(hidden, c2, 1, act=False)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.project(self.dw2(self.expand(self.dw1(x))))
        return x + y if self.add else y


class C2f_UIB(C2f):
    """Keep C2f fusion and replace its internal bottlenecks with UIB blocks."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(UIB(self.c, self.c, shortcut=shortcut) for _ in range(n))


class Detect_ALDH(Detect):
    """M4's asymmetric branches with standard Detect decoding, loss, and export."""

    def __init__(self, nc=80, ch=()):
        super().__init__(nc, ch)
        c_reg = max(16, ch[0] // 4, self.reg_max * 4)
        c_cls = max(ch[0], min(nc, 100))
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                Conv(c, c_reg, 3),
                DWConv(c_reg, c_reg, 3),
                Conv(c_reg, c_reg, 1),
                nn.Conv2d(c_reg, 4 * self.reg_max, 1),
            )
            for c in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                DWConv(c, c, 3),
                Conv(c, c_cls, 1),
                DWConv(c_cls, c_cls, 3),
                Conv(c_cls, c_cls, 1),
                nn.Conv2d(c_cls, nc, 1),
            )
            for c in ch
        )
        # DetectionModel computes strides and initializes these branches' biases.
