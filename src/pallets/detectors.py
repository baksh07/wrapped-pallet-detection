"""Three open-vocabulary detectors behind one interface: set_prompt(text), then detector(image) -> (boxes_xyxy, scores)."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


class Detector:
    name = "base"

    def __init__(self, device: str, low_conf: float):
        self.device, self.low_conf, self.prompt = device, low_conf, None

    def set_prompt(self, prompt: str) -> None:
        self.prompt = prompt

    def __call__(self, im: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class GroundingDino(Detector):
    name = "grounding-dino-tiny"

    def __init__(self, device, low_conf, model_id="IDEA-Research/grounding-dino-tiny"):
        super().__init__(device, low_conf)
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def __call__(self, im):
        text = self.prompt.lower().rstrip(".") + "."  # Grounding DINO expects lower case phrases ending with a dot
        inputs = self.proc(images=im, text=text, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        kw = dict(text_threshold=self.low_conf, target_sizes=[im.size[::-1]])
        try:
            r = self.proc.post_process_grounded_object_detection(out, inputs.input_ids, threshold=self.low_conf, **kw)[0]
        except TypeError:  # older transformers
            r = self.proc.post_process_grounded_object_detection(out, inputs.input_ids, box_threshold=self.low_conf, **kw)[0]
        return r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()


class OwlV2(Detector):
    name = "owlv2-base"

    def __init__(self, device, low_conf, model_id="google/owlv2-base-patch16-ensemble"):
        super().__init__(device, low_conf)
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.proc = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def __call__(self, im):
        inputs = self.proc(text=[[self.prompt]], images=im, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        s = max(im.size)  # OWLv2 pads the image to a square, so boxes are scaled to the padded size
        sizes = torch.tensor([[s, s]])
        if hasattr(self.proc, "post_process_grounded_object_detection"):   # transformers >= 4.47
            r = self.proc.post_process_grounded_object_detection(out, threshold=self.low_conf, target_sizes=sizes)[0]
        else:
            r = self.proc.post_process_object_detection(out, threshold=self.low_conf, target_sizes=sizes)[0]
        return r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()


class YoloWorld(Detector):
    name = "yolo-world-v2-s"

    def __init__(self, device, low_conf, weights="yolov8s-worldv2.pt"):
        super().__init__(device, low_conf)
        from ultralytics import YOLO
        self.model = YOLO(weights)

    def set_prompt(self, prompt):
        super().set_prompt(prompt)
        self.model.set_classes([prompt])  # text is encoded once, then the model runs like a normal YOLO

    def __call__(self, im):
        r = self.model.predict(im, conf=self.low_conf, device=self.device, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()


class Dummy(Detector):
    """Fixed boxes, no weights. Used by smoke tests to exercise the pipeline without a GPU."""
    name = "dummy"

    def __call__(self, im):
        w, h = im.size
        return np.array([[0, 0, w / 2, h / 2], [w / 4, h / 4, w, h]], float), np.array([0.9, 0.3])


class YoloWorldX(YoloWorld):
    """Largest YOLO-World v2: slower, but a stronger text-image alignment than the small one."""
    name = "yolo-world-v2-x"

    def __init__(self, device, low_conf):
        super().__init__(device, low_conf, weights="yolov8x-worldv2.pt")


REGISTRY = {cls.name: cls for cls in (GroundingDino, OwlV2, YoloWorld, YoloWorldX, Dummy)}


def build_detector(name: str, device: str, low_conf: float) -> Detector:
    if name not in REGISTRY:
        raise KeyError(f"Unknown model {name}. Options: {list(REGISTRY)}")
    return REGISTRY[name](device, low_conf)
