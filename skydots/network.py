"""The trainable YOLOX network (phase 3). Model and loss are the official code of Megvii (Apache-2.0).

Only this file needs PyTorch. Finding objects in photos still works without it.
"""

import sys
from pathlib import Path

import numpy as np
import torch

from skydots.classes import CLASS_NAMES
from skydots.detector import RESIZE_METHODS, Detector, class_columns, make_grid, our_coco_classes

YOLOX_FOLDER = Path(__file__).resolve().parent.parent / "third_party/YOLOX"

MODELS = {
    "nano": {"depth": 0.33, "width": 0.25, "depthwise": True, "size": 416},
    "s": {"depth": 0.33, "width": 0.50, "depthwise": False, "size": 640},
}
WEIGHT_DECAY = 5e-4
MOMENTUM = 0.9


def build(name, weights_path):
    """A YOLOX model for our six classes that starts with the COCO weights."""
    sys.path.insert(0, str(YOLOX_FOLDER))
    from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

    shape = MODELS[name]
    backbone = YOLOPAFPN(shape["depth"], shape["width"], depthwise=shape["depthwise"])
    head = YOLOXHead(len(CLASS_NAMES), shape["width"], depthwise=shape["depthwise"])
    head.decode_in_inference = False  # skydots/detector.py decodes the boxes
    model = YOLOX(backbone, head)
    for part in model.modules():
        if isinstance(part, torch.nn.BatchNorm2d):
            part.eps = 1e-3  # the values of the official training
            part.momentum = 0.03
    saved = torch.load(weights_path, map_location="cpu", weights_only=False)
    model.load_state_dict(keep_our_classes(saved["model"]))
    return model


def keep_our_classes(state):
    """Keep only the six of the 80 COCO classes that we need, so the model does not start at zero."""
    smaller = {}
    for name, values in state.items():
        if "cls_preds" in name:
            values = values[our_coco_classes()]
        smaller[name] = values
    return smaller


def compute_loss(model, images, targets):
    """The loss and its three parts.

    The backbone may use short numbers (bfloat16) on the GPU because that is fast. The head must not:
    near 400, a bfloat16 number moves in steps of 2 pixels. That would be terrible for tiny boxes.
    """
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        features = model.backbone(images)
    features = [feature.float() for feature in features]
    total, box, objectness, name, _, _ = model.head(features, targets, images)
    return {"total": total, "box": box, "objectness": objectness, "name": name}


def make_optimizer(model, learning_rate):
    """SGD as in the official training: no weight decay on biases and batch norms."""
    with_decay = []
    without_decay = []
    for values in model.parameters():
        if values.ndim > 1:
            with_decay.append(values)
        else:
            without_decay.append(values)
    groups = [
        {"params": with_decay, "weight_decay": WEIGHT_DECAY},
        {"params": without_decay, "weight_decay": 0.0},
    ]
    return torch.optim.SGD(groups, lr=learning_rate, momentum=MOMENTUM, nesterov=True)


class TorchDetector(Detector):
    """The normal detector, but a PyTorch model answers. So training is scored by the same code as phase 1."""

    def __init__(self, model, input_size, device, resize="linear"):
        """Use this model. It must already be on the device."""
        self.model = model.eval()
        self.device = device
        self.resize_method = RESIZE_METHODS[resize]
        self.input_size = input_size
        self.cells, self.strides = make_grid(input_size)
        self.columns = class_columns(len(CLASS_NAMES))
        self.last_times = {}

    def ask_network(self, network_input):
        """Return the answer of the network: one row for each cell."""
        with torch.inference_mode():
            answer = self.model(torch.from_numpy(network_input).to(self.device))
        return answer[0].float().cpu().numpy().astype(np.float32)


def export_onnx(model, input_size, path):
    """Save the model as an ONNX file that runs without PyTorch."""
    model = model.eval().cpu()
    example = torch.zeros(1, 3, input_size, input_size)
    torch.onnx.export(
        model, example, str(path),
        input_names=["images"], output_names=["output"], opset_version=11, dynamo=False,
    )
