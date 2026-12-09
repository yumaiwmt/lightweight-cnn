
import torch.nn as nn

from ultralytics.nn.modules import Conv, DWConv, Detect


def modify_m4(model):
    """
    Asymmetric Lightweight Decoupled Head.

    Regression:
        Standard Conv -> DWConv -> PWConv
        -> Box prediction

    Classification:
        DWConv -> PWConv -> DWConv -> PWConv
        -> Class prediction
    """

    head = model.model[-1]

    assert isinstance(head, Detect), (
        "Expected an Ultralytics Detect head"
    )

    assert head.nl == 3, (
        "Expected P3, P4 and P5 detection"
    )

    assert not head.end2end, (
        "Expected a standard YOLOv8 detection head"
    )

    # Read input channels from the existing head
    ch = tuple(
        branch[0].conv.in_channels
        for branch in head.cv2
    )

    nc = head.nc

    # Preserve original intermediate widths
    c_reg = max(
        16, ch[0] // 4, head.reg_max * 4
    )
    c_cls = max(ch[0], min(nc, 100))

    # Bounding-box regression
    head.cv2 = nn.ModuleList(
        nn.Sequential(
            Conv(c, c_reg, 3),
            DWConv(c_reg, c_reg, 3),
            Conv(c_reg, c_reg, 1),
            nn.Conv2d(c_reg, 4 * head.reg_max, 1)
        )
        for c in ch
    )

    # Classification
    head.cv3 = nn.ModuleList(
        nn.Sequential(
            DWConv(c, c, 3),
            Conv(c, c_cls, 1),
            DWConv(c_cls, c_cls, 3),
            Conv(c_cls, c_cls, 1),
            nn.Conv2d(c_cls, nc, 1)
        )
        for c in ch
    )

    # Initialize new prediction-layer biases
    head.bias_init()

    print("M4: ALDH successfully applied")
    print(f"Detection input channels: {ch}")

    return model
