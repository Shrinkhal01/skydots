"""Runs a YOLOX model on one photo and returns boxes in photo pixels."""

import time

import cv2
import numpy as np
import onnxruntime

from skydots.boxes import nms
from skydots.classes import CLASS_NAMES, FROM_COCO

GRAY = 114
STRIDES = [8, 16, 32]
NMS_IOU = 0.5
RESIZE_METHODS = {"linear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA}


class Detector:
    """A YOLOX model in an ONNX file."""

    def __init__(self, onnx_path, threads=1, resize="linear"):
        """Load the model and read its input size."""
        self.resize_method = RESIZE_METHODS[resize]
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            str(onnx_path), options, providers=["CPUExecutionProvider"]
        )
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.input_size = model_input.shape[2]
        self.cells, self.strides = make_grid(self.input_size)
        self.columns = class_columns(self.session.get_outputs()[0].shape[2] - 5)
        self.last_times = {}

    def detect(self, image_bgr, score_limit):
        """Find objects of our six classes, in photo pixels, cut at the photo border."""
        found = self._run(image_bgr, score_limit, self.columns)
        height, width = image_bgr.shape[:2]
        return clip_to_photo(found, width, height)

    def _detect_coco(self, image_bgr, score_limit):
        """Find objects of all 80 COCO classes, not cut. Used to check the model."""
        return self._run(image_bgr, score_limit, list(range(80)))

    def ask_network(self, network_input):
        """Return the answer of the network: one row for each cell."""
        return self.session.run(None, {self.input_name: network_input})[0][0]

    def _run(self, image_bgr, score_limit, columns):
        """Prepare the photo, run the network, decode its answer, and time the three steps."""
        start = time.perf_counter()
        canvas, ratio = letterbox(image_bgr, self.input_size, self.resize_method)
        network_input = to_network_input(canvas)

        prepared = time.perf_counter()
        rows = self.ask_network(network_input)

        answered = time.perf_counter()
        boxes = decode(rows[:, 0:4], self.cells, self.strides) / ratio
        objectness = rows[:, 4:5]
        class_probability = rows[:, 5:][:, columns]
        found = pick(boxes, objectness * class_probability, score_limit)
        decoded = time.perf_counter()

        self.last_times = {
            "prepare": (prepared - start) * 1000,
            "network": (answered - prepared) * 1000,
            "decode": (decoded - answered) * 1000,
        }
        return found


def class_columns(class_count):
    """Where our six classes stand in the answer. A COCO model knows 80 classes, our own model only six."""
    if class_count == len(CLASS_NAMES):
        return list(range(class_count))
    return our_coco_classes()


def our_coco_classes():
    """Return the COCO class number for each of our labels, in label order."""
    coco_classes = [0] * len(CLASS_NAMES)
    for coco_class, label in FROM_COCO.items():
        coco_classes[label] = coco_class
    return coco_classes


def letterbox(image, size, method=cv2.INTER_LINEAR):
    """Resize without changing the shape, and put the photo at the top left of a gray square."""
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_width = int(width * ratio)
    new_height = int(height * ratio)
    resized = cv2.resize(image, (new_width, new_height), interpolation=method)
    canvas = np.full((size, size, 3), GRAY, dtype=np.uint8)
    canvas[:new_height, :new_width] = resized
    return canvas, ratio


def to_network_input(canvas):
    """Change (height, width, colour) bytes to (1, colour, height, width) floats, 0 to 255."""
    colour_first = canvas.transpose(2, 0, 1)
    one_photo = colour_first[np.newaxis]
    return np.ascontiguousarray(one_photo, dtype=np.float32)


def make_grid(size):
    """Return the cell (x, y) and the stride for each row of the network output."""
    all_cells = []
    all_strides = []
    for stride in STRIDES:
        cells_per_side = size // stride
        xs, ys = np.meshgrid(np.arange(cells_per_side), np.arange(cells_per_side))
        cells = np.stack([xs.ravel(), ys.ravel()], axis=1)
        all_cells.append(cells)
        all_strides.append(np.full((len(cells), 1), stride))
    cells = np.concatenate(all_cells).astype(np.float32)
    strides = np.concatenate(all_strides).astype(np.float32)
    return cells, strides


def decode(raw_boxes, cells, strides):
    """Turn raw numbers (x, y, w, h) into corner boxes in network pixels."""
    centres = (raw_boxes[:, 0:2] + cells) * strides
    sizes = np.exp(raw_boxes[:, 2:4]) * strides
    top_left = centres - sizes / 2
    bottom_right = centres + sizes / 2
    return np.concatenate([top_left, bottom_right], axis=1)


def pick(boxes, class_scores, score_limit):
    """Keep every (row, class) pair above the limit, then remove doubles with NMS."""
    rows, labels = np.nonzero(class_scores > score_limit)
    scores = class_scores[rows, labels]
    found = {
        "boxes": boxes[rows].astype(np.float32),
        "scores": scores.astype(np.float32),
        "labels": labels.astype(np.int64),
    }
    kept = nms(found["boxes"], found["scores"], found["labels"], NMS_IOU)
    return keep(found, kept)


def clip_to_photo(found, width, height):
    """Cut boxes at the photo border and drop boxes that lie outside."""
    boxes = found["boxes"].copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    has_width = boxes[:, 2] > boxes[:, 0]
    has_height = boxes[:, 3] > boxes[:, 1]
    clipped = {"boxes": boxes, "scores": found["scores"], "labels": found["labels"]}
    return keep(clipped, has_width & has_height)


def keep(found, chosen):
    """Return only the chosen detections."""
    return {
        "boxes": found["boxes"][chosen],
        "scores": found["scores"][chosen],
        "labels": found["labels"][chosen],
    }
