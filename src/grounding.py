"""Region grounding / object detection (optional components).

Grounding answers *where* things are; it does not by itself name them (segmentation masks are
class-agnostic). All boxes are returned in the pixel coordinates of the image passed in; the
pipeline maps them back to the original image (see ``src/multiscale.py``).

Adapters
--------
* :class:`HFZeroShotGrounder` - open-vocabulary detector through the transformers
  ``zero-shot-object-detection`` pipeline (OWL-ViT / OWLv2 / Grounding DINO checkpoints).
* :class:`VLMGrounder`        - asks a VLM for boxes as JSON; every box is sanity-checked.
  Independent evidence only if that VLM is not the one that wrote the caption.
* :class:`Florence2Grounder`  - Florence-2 task prompts (``<CAPTION_TO_PHRASE_GROUNDING>``, ``<OD>``).

None of them downloads anything before first use, and a missing dependency or weight set raises
``VLMUnavailable`` which the pipeline treats as "grounding unavailable" (never as "no objects").
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from config import MODEL_CACHE_DIR
from .vision_models import VisionLanguageModel, extract_json, infer_family, resolve_cached_hf_snapshot
from .vision_types import BBox, Detection, VLMUnavailable, short

# A modest generic vocabulary used when a detector must be run without any text queries.
GENERIC_VOCAB: List[str] = (
    "person,man,woman,child,dog,cat,horse,cow,sheep,bird,fish,insect,tree,flower,plant,grass,car,truck,bus,bicycle,"
    "motorcycle,boat,airplane,train,building,house,bridge,road,chair,table,sofa,bed,door,window,cup,bottle,bowl,"
    "plate,food,fruit,laptop,computer,keyboard,phone,television,book,paper,sign,text,clock,bag,backpack,umbrella,"
    "ball,toy,guitar,camera,machine,tool,sword,weapon,hat,shirt,jacket,glasses,mountain,water,sky,cloud,snow"
).split(",")


def nms(dets: Sequence[Detection], iou_thr: float = 0.5, same_label_only: bool = True) -> List[Detection]:
    """Greedy non-maximum suppression (score-descending)."""
    keep: List[Detection] = []
    for d in sorted(dets, key=lambda x: -(x.score if x.score is not None else 0.0)):
        if all(not ((not same_label_only or k.label == d.label) and k.box.iou(d.box) > iou_thr) for k in keep):
            keep.append(d)
    return keep


def sane_box(b: BBox, w: int, h: int, min_frac: float = 0.002) -> bool:
    """Reject degenerate / absurd boxes: tiny, inverted, or covering nothing of the image."""
    return b.valid(2.0) and b.area >= min_frac * w * h * 0.1 and b.x1 > 0 and b.y1 > 0 and b.x0 < w and b.y0 < h


class Grounder(ABC):
    name = "grounder"
    family = "detector"
    simulated = False

    def available(self) -> Tuple[bool, str]:
        return True, ""

    @abstractmethod
    def detect(self, image: Image.Image, queries: Optional[Sequence[str]] = None,
               max_detections: int = 50) -> List[Detection]:
        ...

    local: bool = False
    name: str = "grounder"

    def unload(self) -> None:  # pragma: no cover
        pass

    def estimate_vram_gb(self) -> Optional[float]:
        return None


_DETECTOR_GB = (("owlv2-large", 2.2), ("owlv2", 1.0), ("owlvit", 1.0), ("grounding-dino-base", 1.5), ("grounding-dino", 1.0),
                ("florence-2-large", 2.0), ("florence-2-base", 1.0))


def detector_vram_gb(model_id: str) -> float:
    """Rough resident footprint by model id (ESTIMATES; unknown ids are assumed large enough to be sequenced)."""
    m = model_id.lower()
    for needle, g in _DETECTOR_GB:
        if needle in m:
            return g
    return 2.0


class HFZeroShotGrounder(Grounder):
    """Open-vocabulary detection with a transformers ``zero-shot-object-detection`` pipeline."""
    local = True

    def estimate_vram_gb(self) -> float:
        return detector_vram_gb(self.model_id)

    @property
    def device_hint(self) -> str:
        from .caption_generator import detect_device
        return "cuda" if (self._device_req or detect_device()) == "cuda" else "cpu"

    @device_hint.setter
    def device_hint(self, value: str) -> None:
        self._device_req = value

    def __init__(self, model_id: str, device: Optional[str] = None, threshold: float = 0.08,
                 cache_dir: Optional[str] = MODEL_CACHE_DIR, pipe: Any = None,
                 local_files_only: bool = False, revision: Optional[str] = None) -> None:
        self.name = model_id
        self.family = "detector:" + infer_family(model_id)
        self.model_id, self.threshold, self.cache_dir = model_id, threshold, cache_dir
        self.local_files_only, self.revision = bool(local_files_only), revision
        self._device_req, self._pipe = device, pipe

    def available(self) -> Tuple[bool, str]:
        if self._pipe is not None:
            return True, ""
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except Exception as exc:
            return False, f"detector needs torch + transformers: {exc}"
        return True, ""

    def _load(self) -> Any:
        if self._pipe is None:
            try:
                from transformers import pipeline
                from .caption_generator import detect_device
                dev = self._device_req or detect_device()
                model_path = (resolve_cached_hf_snapshot(self.model_id, cache_dir=self.cache_dir,
                                                         revision=self.revision)
                              if self.local_files_only else self.model_id)
                self._pipe = pipeline("zero-shot-object-detection", model=model_path,
                                      device=0 if dev == "cuda" else -1)
            except Exception as exc:
                raise VLMUnavailable(f"Could not load detector '{self.model_id}': {short(str(exc), 300)}") from exc
        return self._pipe

    def detect(self, image, queries=None, max_detections=50) -> List[Detection]:
        labels = [q.strip().lower() for q in (queries or GENERIC_VOCAB) if q and q.strip()]
        if not labels:
            return []
        pipe = self._load()
        w, h = image.size
        out: List[Detection] = []
        try:
            raw = pipe(image.convert("RGB"), candidate_labels=labels, threshold=self.threshold)
        except TypeError:
            raw = pipe(image.convert("RGB"), candidate_labels=labels)
        for r in raw or []:
            b = r["box"]
            box = BBox(b["xmin"], b["ymin"], b["xmax"], b["ymax"]).clamp(w, h)
            lab = str(r["label"]).strip(" .").lower()
            if r.get("score", 0) >= self.threshold and sane_box(box, w, h):
                out.append(Detection(lab, box, float(r["score"]), self.model_id, family=self.family))
        return nms(out)[:max_detections]

    def unload(self) -> None:
        self._pipe = None


class VLMGrounder(Grounder):
    """Ask a VLM to localise named objects. Boxes are requested as ``[x0,y0,x1,y1]`` in 0-1000 and validated."""

    PROMPT = ("Locate each of the following in the image, if (and only if) it is clearly visible: {names}.\n"
              "Return ONLY JSON: a list of objects {{\"label\": str, \"box\": [x0, y0, x1, y1]}} where the box uses "
              "coordinates normalised to 0-1000 (x to the right, y downward, origin top-left). "
              "Omit anything you cannot see. Do not guess.")

    def __init__(self, model: VisionLanguageModel, call: Optional[Callable[..., Any]] = None,
                 coord_format: str = "xyxy") -> None:
        self.model, self._call, self.coord_format = model, call, coord_format
        self.name = f"vlm-grounding:{model.model_id}"
        self.family = f"vlm:{model.family or infer_family(model.model_id, model.provider)}"
        self.simulated = model.simulated

    def available(self) -> Tuple[bool, str]:
        return self.model.available()

    def detect(self, image, queries=None, max_detections=50) -> List[Detection]:
        names = ", ".join(dict.fromkeys(q.strip() for q in (queries or []) if q.strip())) or "the main objects"
        prompt = self.PROMPT.format(names=names)
        resp = (self._call(self.model, [image], prompt, json_mode=True, purpose="grounding")
                if self._call else self.model.generate([image], prompt, json_mode=True, purpose="grounding"))
        data = extract_json(resp.text)
        if isinstance(data, dict):
            data = data.get("objects") or data.get("detections") or list(data.values())[0] if data else []
        w, h = image.size
        out: List[Detection] = []
        for item in data if isinstance(data, list) else []:
            try:
                x0, y0, x1, y1 = [float(v) for v in item["box"]]
                if self.coord_format == "yxyx":
                    x0, y0, x1, y1 = y0, x0, y1, x1
                box = BBox.from_norm(x0, y0, x1, y1, w, h, scale=1000.0)
                if sane_box(box, w, h) and str(item.get("label", "")).strip():
                    out.append(Detection(str(item["label"]).strip().lower(), box, None, self.name,
                                         simulated=self.simulated, family=self.family))
            except (KeyError, TypeError, ValueError):
                continue
        return nms(out)[:max_detections]


class Florence2Grounder(Grounder):
    """Florence-2 grounding via task prompts. Loads with transformers; ``trust_remote_code`` is opt-in."""
    local = True

    def estimate_vram_gb(self) -> float:
        return detector_vram_gb(self.model_id)

    @property
    def device_hint(self) -> str:
        from .caption_generator import detect_device
        return "cuda" if (self._device_req or detect_device()) == "cuda" else "cpu"

    @device_hint.setter
    def device_hint(self, value: str) -> None:
        self._device_req = value

    def __init__(self, model_id: str = "microsoft/Florence-2-large", device: Optional[str] = None,
                 trust_remote_code: bool = False, cache_dir: Optional[str] = MODEL_CACHE_DIR,
                 model: Any = None, processor: Any = None) -> None:
        self.name = model_id
        self.family = "detector:florence"
        self.model_id, self.trust_remote_code, self.cache_dir = model_id, trust_remote_code, cache_dir
        self._device_req, self._model, self._processor = device, model, processor

    def available(self) -> Tuple[bool, str]:
        if self._model is not None:
            return True, ""
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except Exception as exc:
            return False, f"Florence-2 needs torch + transformers: {exc}"
        return True, ""

    def _load(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor
            from .caption_generator import detect_device
            dev = self._device_req or detect_device()
            self._processor = AutoProcessor.from_pretrained(self.model_id, cache_dir=self.cache_dir,
                                                            trust_remote_code=self.trust_remote_code)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_id, cache_dir=self.cache_dir,
                                                               trust_remote_code=self.trust_remote_code).to(dev).eval()
        except Exception as exc:
            self._model = self._processor = None
            raise VLMUnavailable(f"Could not load Florence-2 '{self.model_id}': {short(str(exc), 300)} "
                                 "(older transformers need trust_remote_code=True for this checkpoint)") from exc

    def run_task(self, image: Image.Image, task: str, text: str = "") -> Dict[str, Any]:
        import torch
        self._load()
        inputs = self._processor(text=task + text, images=image.convert("RGB"), return_tensors="pt")
        inputs = inputs.to(self._model.device)
        with torch.inference_mode():
            ids = self._model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                                       max_new_tokens=512, num_beams=3, do_sample=False)
        raw = self._processor.batch_decode(ids, skip_special_tokens=False)[0]
        return self._processor.post_process_generation(raw, task=task, image_size=image.size)

    def detect(self, image, queries=None, max_detections=50) -> List[Detection]:
        w, h = image.size
        out: List[Detection] = []
        if queries:
            res = self.run_task(image, "<CAPTION_TO_PHRASE_GROUNDING>", ", ".join(queries))
            key = "<CAPTION_TO_PHRASE_GROUNDING>"
        else:
            res = self.run_task(image, "<OD>")
            key = "<OD>"
        block = res.get(key, {})
        for lab, bb in zip(block.get("labels", []), block.get("bboxes", [])):
            box = BBox(*[float(v) for v in bb]).clamp(w, h)
            if lab and sane_box(box, w, h):
                out.append(Detection(str(lab).strip().lower(), box, None, self.name, family=self.family))
        return nms(out)[:max_detections]

    def unload(self) -> None:
        self._model = self._processor = None


# --------------------------------------------------------------------------- #
# Geometry between detections (deterministic, model-free evidence for spatial relations)
# --------------------------------------------------------------------------- #
def spatial_relation(a: BBox, b: BBox) -> Dict[str, bool]:
    """Which relations hold between box ``a`` and box ``b`` (a REL b). Image y grows downward."""
    ax, ay = a.center
    bx, by = b.center
    inside = a.intersection_over_self(b) > 0.9
    contains = b.intersection_over_self(a) > 0.9
    overlap_x = min(a.x1, b.x1) - max(a.x0, b.x0) > 0
    return {
        "left of": ax < b.x0 + 0.25 * b.width and ax < bx,
        "right of": ax > b.x1 - 0.25 * b.width and ax > bx,
        "above": ay < by and a.y1 <= b.y0 + 0.35 * b.height and overlap_x,
        "below": ay > by and a.y0 >= b.y1 - 0.35 * b.height and overlap_x,
        "on top of": ay < by and overlap_x and a.y1 >= b.y0 - 0.1 * b.height and a.y1 <= b.y0 + 0.5 * b.height,
        "inside": inside, "contains": contains,
        "next to": 0 < a.iou(b) < 0.5 or (abs(ax - bx) < 2.5 * max(a.width, b.width) and abs(ay - by) < 1.5 * max(a.height, b.height)),
        "overlapping": a.iou(b) > 0.05,
    }
