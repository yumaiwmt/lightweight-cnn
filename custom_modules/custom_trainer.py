
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import initialize_weights

from .uib import modify_m2
from .aldh import modify_m4


class M2Trainer(DetectionTrainer):

    def get_model(
        self, cfg=None, weights=None, verbose=True
    ):

        model = super().get_model(
            cfg=cfg,
            weights=None,
            verbose=False
        )

        model = modify_m2(model)

        initialize_weights(model)

        if weights is not None:
            model.load(weights)

        if verbose:
            model.info()

        return model


class M4Trainer(DetectionTrainer):

    def get_model(
        self, cfg=None, weights=None, verbose=True
    ):

        model = super().get_model(
            cfg=cfg,
            weights=None,
            verbose=False
        )

        model = modify_m4(model)

        initialize_weights(model)

        if weights is not None:
            model.load(weights)

        if verbose:
            model.info()

        return model
