
import torch.nn as nn

from ultralytics.nn.modules import C2f, Conv, DWConv


class UIB(nn.Module):
    """
    MobileNetV4 ExtraDW-inspired
    Universal Inverted Bottleneck.
    """

    def __init__(
        self, c1, c2, shortcut=True, expand=2.0
    ):
        super().__init__()

        hidden = int(c1 * expand)

        self.dw1 = DWConv(c1, c1, 3, act=False)
        self.expand = Conv(c1, hidden, 1)
        self.dw2 = DWConv(hidden, hidden, 3)
        self.project = Conv(hidden, c2, 1, act=False)

        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.dw1(x)
        y = self.expand(y)
        y = self.dw2(y)
        y = self.project(y)

        return x + y if self.add else y


def modify_m2(model):
    """
    Replace backbone C2f bottlenecks with UIB
    at layers 4, 6 and 8.
    """

    for i in (4, 6, 8):

        block = model.model[i]

        assert isinstance(block, C2f), (
            f"Expected C2f at layer {i}, "
            f"got {type(block).__name__}"
        )

        channels = block.c
        repeats = len(block.m)

        block.m = nn.ModuleList(
            UIB(
                channels,
                channels,
                shortcut=True,
                expand=2.0
            )
            for _ in range(repeats)
        )

        print(
            f"M2: Layer {i} modified "
            f"with {repeats} UIB blocks"
        )

    return model
