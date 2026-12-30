"""Optional specialist tools: OCR engines and structured extractors for documents, charts,
diagrams and tables, each with deterministic validation.

Design rules
------------
* A specialist is only run when the task router asks for it (never on every image).
* A VLM's structured extraction is **validated against an independent OCR read** where one exists:
  every text field is checked for presence in the OCR text, chart trends are recomputed from the
  extracted numbers, diagram edges must reference extracted nodes. Fields that cannot be
  confirmed are reported as ``unconfirmed`` - they are not silently trusted.
* A missing OCR dependency never blocks ordinary captioning: :class:`OCRUnavailable` is caught by
  the pipeline and the validation simply reports "no independent OCR".
"""
from __future__ import annotations

import difflib
import math
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from .vision_models import VisionLanguageModel, extract_json, infer_family
from .vision_types import BBox, VLMError, VLMUnavailable, short


# --------------------------------------------------------------------------- #
# OCR
# --------------------------------------------------------------------------- #
class OCRUnavailable(VLMUnavailable):
    pass


@dataclass
class OCRLine:
    text: str
    box: Optional[BBox] = None
    confidence: Optional[float] = None      # engine confidence: UNCALIBRATED


@dataclass
class OCRResult:
    lines: List[OCRLine]
    engine: str
    family: str
    simulated: bool = False
    independent_of_generator: bool = True

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines if l.text.strip())

    def to_dict(self) -> Dict[str, Any]:
        return {"engine": self.engine, "simulated": self.simulated,
                "lines": [{"text": l.text, "box": l.box.to_list() if l.box else None, "confidence": l.confidence}
                          for l in self.lines]}


def reading_order(lines: Sequence[OCRLine]) -> List[OCRLine]:
    """Sort lines top-to-bottom, then left-to-right, grouping lines whose centres are within half a line height."""
    boxed = [l for l in lines if l.box is not None]
    unboxed = [l for l in lines if l.box is None]
    boxed.sort(key=lambda l: (l.box.center[1], l.box.x0))     # type: ignore[union-attr]
    rows: List[List[OCRLine]] = []
    for l in boxed:
        if rows and abs(l.box.center[1] - rows[-1][0].box.center[1]) < 0.5 * max(l.box.height, rows[-1][0].box.height):  # type: ignore[union-attr]
            rows[-1].append(l)
        else:
            rows.append([l])
    ordered = [l for r in rows for l in sorted(r, key=lambda x: x.box.x0)]            # type: ignore[union-attr]
    return ordered + unboxed


class OCREngine(ABC):
    name = "ocr"
    family = "ocr"
    simulated = False

    def available(self) -> Tuple[bool, str]:
        return True, ""

    @abstractmethod
    def read(self, image: Image.Image) -> OCRResult:
        ...


class PaddleOCREngine(OCREngine):
    """PaddleOCR (optional dependency). Handles both the 2.x ``.ocr()`` and 3.x ``.predict()`` APIs."""
    name = "paddleocr"
    family = "ocr:paddle"

    def __init__(self, lang: str = "en", engine: Any = None,
                 local_model_dirs: Optional[Dict[str, str]] = None,
                 local_files_only: bool = False) -> None:
        self.lang, self._engine = lang, engine
        self.local_model_dirs = dict(local_model_dirs or {})
        self.local_files_only = bool(local_files_only)

    def available(self) -> Tuple[bool, str]:
        if self._engine is not None:
            return True, ""
        try:
            import paddleocr  # noqa: F401
            return True, ""
        except Exception as exc:
            return False, ("PaddleOCR not installed (pip install paddleocr paddlepaddle); "
                           f"import error: {short(str(exc), 120)}")

    def _load(self) -> Any:
        if self._engine is None:
            try:
                from paddleocr import PaddleOCR
                if self.local_files_only:
                    required = {"det_model_dir", "rec_model_dir"}
                    if not required.issubset(self.local_model_dirs) or any(
                            not os.path.isdir(self.local_model_dirs.get(key, "")) for key in required):
                        raise OCRUnavailable("local-only PaddleOCR requires existing det_model_dir and rec_model_dir")
                    options = {key: value for key, value in self.local_model_dirs.items()
                               if key in {"det_model_dir", "rec_model_dir", "cls_model_dir"}}
                    try:
                        self._engine = PaddleOCR(lang=self.lang, use_textline_orientation=True, **options)
                    except TypeError as exc:
                        raise OCRUnavailable("installed PaddleOCR cannot accept explicit local model directories; refusing implicit downloads") from exc
                else:
                    try:
                        self._engine = PaddleOCR(lang=self.lang, use_textline_orientation=True)
                    except TypeError:
                        self._engine = PaddleOCR(lang=self.lang, use_angle_cls=True)
            except Exception as exc:
                raise OCRUnavailable(f"Could not initialise PaddleOCR: {short(str(exc), 300)}") from exc
        return self._engine

    @staticmethod
    def _poly_box(poly: Any) -> Optional[BBox]:
        try:
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            return BBox(min(xs), min(ys), max(xs), max(ys))
        except (TypeError, ValueError, IndexError):
            return None

    def read(self, image: Image.Image) -> OCRResult:
        import numpy as np
        eng = self._load()
        arr = np.asarray(image.convert("RGB"))[:, :, ::-1]            # PaddleOCR expects BGR
        lines: List[OCRLine] = []
        try:
            res = eng.predict(arr) if hasattr(eng, "predict") else eng.ocr(arr)
        except Exception as exc:
            raise OCRUnavailable(f"PaddleOCR failed: {short(str(exc), 300)}") from exc
        for page in res or []:
            if isinstance(page, dict) or hasattr(page, "get"):         # 3.x result object
                texts = page.get("rec_texts", []) or []
                scores = page.get("rec_scores", []) or [None] * len(texts)
                polys = page.get("rec_polys", None)
                polys = polys if polys is not None else page.get("dt_polys", [None] * len(texts))
                for t, s, p in zip(texts, scores, polys):
                    lines.append(OCRLine(str(t), self._poly_box(p) if p is not None else None,
                                         float(s) if s is not None else None))
            else:                                                       # 2.x: [[poly, (text, conf)], ...]
                for item in page or []:
                    try:
                        lines.append(OCRLine(str(item[1][0]), self._poly_box(item[0]), float(item[1][1])))
                    except (TypeError, IndexError, ValueError):
                        continue
        return OCRResult(reading_order(lines), self.name, self.family)


class VLMOCREngine(OCREngine):
    """Transcription by a VLM. Has no boxes; independent of the generator only if it is a different family."""

    PROMPT = ("Transcribe ALL text visible in the image exactly as written, line by line, in reading order. "
              "Write [illegible] for anything you cannot read. Do not describe the image, do not correct spelling, "
              "do not add text that is not there. If there is no text, reply with exactly: NO_TEXT")

    def __init__(self, model: VisionLanguageModel, generator_family: str = "", call: Optional[Callable[..., Any]] = None) -> None:
        self.model, self._call = model, call
        self.name = f"vlm-ocr:{model.model_id}"
        self.family = f"vlm:{model.family or infer_family(model.model_id, model.provider)}"
        self.simulated = model.simulated
        self.independent = bool(generator_family) and (model.family or infer_family(model.model_id, model.provider)) != generator_family

    def available(self) -> Tuple[bool, str]:
        return self.model.available()

    def read(self, image: Image.Image) -> OCRResult:
        r = (self._call(self.model, [image], self.PROMPT, purpose="ocr") if self._call
             else self.model.generate([image], self.PROMPT, purpose="ocr"))
        txt = r.text.strip()
        lines = [] if txt == "NO_TEXT" else [OCRLine(l.strip()) for l in txt.splitlines() if l.strip()]
        return OCRResult(lines, self.name, self.family, self.simulated, self.independent)


# --------------------------------------------------------------------------- #
# Fuzzy text matching
# --------------------------------------------------------------------------- #
_NORM = re.compile(r"[^a-z0-9%.\-+ ]+")


def norm_text(s: str) -> str:
    return " ".join(_NORM.sub(" ", str(s).lower()).split())


def fuzzy_in(needle: str, haystack: str, thr: float = 0.82) -> bool:
    """Is ``needle`` (approximately) contained in ``haystack``? Tolerates OCR typos via windowed difflib ratio."""
    n, h = norm_text(needle), norm_text(haystack)
    if not n:
        return False
    if n in h:
        return True
    ht, nt = h.split(), n.split()
    k = len(nt)
    best = 0.0
    for size in {max(1, k - 1), k, k + 1}:
        for i in range(0, max(1, len(ht) - size + 1)):
            best = max(best, difflib.SequenceMatcher(None, n, " ".join(ht[i:i + size])).ratio())
    return best >= thr


@dataclass
class FieldCheck:
    field: str
    value: str
    status: str                 # confirmed | unconfirmed | conflict | unchecked
    note: str = ""


@dataclass
class ValidationReport:
    checks: List[FieldCheck] = field(default_factory=list)
    independent_ocr: bool = False

    @property
    def confirmed_fraction(self) -> Optional[float]:
        c = [x for x in self.checks if x.status != "unchecked"]
        return (sum(x.status == "confirmed" for x in c) / len(c)) if c else None

    def to_dict(self) -> Dict[str, Any]:
        return {"independent_ocr": self.independent_ocr, "confirmed_fraction": self.confirmed_fraction,
                "checks": [x.__dict__ for x in self.checks]}


def _check_text(rep: ValidationReport, fld: str, value: Any, ocr_text: Optional[str]) -> None:
    if value in (None, "", []):
        return
    v = str(value)
    if ocr_text is None:
        rep.checks.append(FieldCheck(fld, v, "unchecked", "no independent OCR available"))
    elif fuzzy_in(v, ocr_text):
        rep.checks.append(FieldCheck(fld, v, "confirmed", "found in independent OCR text"))
    else:
        rep.checks.append(FieldCheck(fld, v, "unconfirmed", "not found in OCR text (may be a misread, or not text)"))


# --------------------------------------------------------------------------- #
# Structured extractors (VLM) + deterministic validators
# --------------------------------------------------------------------------- #
CHART_PROMPT = (
    "Extract the structure of this chart. Return ONLY JSON with keys: "
    '{"chart_type": "line|bar|pie|scatter|area|other", "title": str|null, '
    '"x_axis": {"label": str|null, "ticks": [str]}, "y_axis": {"label": str|null, "ticks": [str], "unit": str|null}, '
    '"legend": [str], "series": [{"name": str, "points": [{"x": str|number, "y": number|null}]}], '
    '"stated_trend": "increasing|decreasing|flat|mixed|null", "uncertain": [str]}. '
    "Copy text exactly as printed. Put a number in y only if it is printed on the chart or can be read reliably "
    "from the axis; otherwise use null and add a note in 'uncertain'. Do not invent data.")

DIAGRAM_PROMPT = (
    "Extract the structure of this diagram. Return ONLY JSON: "
    '{"diagram_type": str, "title": str|null, "nodes": [{"id": str, "label": str}], '
    '"edges": [{"from": str, "to": str, "label": str|null, "directed": bool}], "notes": [str]}. '
    "Use the exact printed labels. Only include a connection if a line/arrow clearly joins the two items.")

TABLE_PROMPT = (
    'Transcribe this table. Return ONLY JSON: {"header": [str], "rows": [[str]], "notes": [str]}. '
    "Copy cell text exactly. Use an empty string for an empty cell. Do not compute or infer values.")


def _num(v: Any) -> Optional[float]:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return float(v)
    if isinstance(v, str):
        m = re.fullmatch(r"\s*[-+]?\d[\d,]*\.?\d*\s*%?\s*", v)
        if m:
            return float(v.replace(",", "").replace("%", ""))
    return None


def trend_of(values: Sequence[float], flat_tol: float = 0.03) -> str:
    """Trend label of a numeric series: flat / increasing / decreasing (monotone) / mixed."""
    if len(values) < 2:
        return "unknown"
    rng = max(values) - min(values)
    scale = max(abs(sum(values) / len(values)), 1e-9)
    if rng <= flat_tol * scale:
        return "flat"
    steps = [b - a for a, b in zip(values, values[1:])]
    if all(s >= 0 for s in steps) and any(s > 0 for s in steps):
        return "increasing"
    if all(s <= 0 for s in steps) and any(s < 0 for s in steps):
        return "decreasing"
    net = values[-1] - values[0]
    return "increasing" if net > 0.6 * rng else "decreasing" if net < -0.6 * rng else "mixed"


def validate_chart(data: Dict[str, Any], ocr_text: Optional[str]) -> ValidationReport:
    rep = ValidationReport(independent_ocr=ocr_text is not None)
    _check_text(rep, "title", data.get("title"), ocr_text)
    for ax in ("x_axis", "y_axis"):
        a = data.get(ax) or {}
        _check_text(rep, f"{ax}.label", a.get("label"), ocr_text)
        for t in a.get("ticks") or []:
            _check_text(rep, f"{ax}.tick", t, ocr_text)
    for lg in data.get("legend") or []:
        _check_text(rep, "legend", lg, ocr_text)
    for s in data.get("series") or []:
        _check_text(rep, "series.name", s.get("name"), ocr_text)
        ys = [_num(p.get("y")) for p in s.get("points") or [] if isinstance(p, dict)]
        known = [y for y in ys if y is not None]
        for y in known:                                     # numbers printed on the chart should appear in OCR
            txt = f"{y:g}"
            if ocr_text is None:
                rep.checks.append(FieldCheck(f"value[{s.get('name')}]", txt, "unchecked", "no independent OCR available"))
            elif re.search(rf"(?<![\d.]){re.escape(txt)}(?![\d])", ocr_text.replace(",", "")):
                rep.checks.append(FieldCheck(f"value[{s.get('name')}]", txt, "confirmed", "printed value found in OCR"))
            else:
                rep.checks.append(FieldCheck(f"value[{s.get('name')}]", txt, "unconfirmed",
                                             "not printed on the chart: an estimate read from the axis, or a misread"))
        if len(known) >= 2 and data.get("stated_trend") in ("increasing", "decreasing", "flat", "mixed"):
            computed = trend_of(known)
            ok = computed == data["stated_trend"] or "unknown" == computed
            rep.checks.append(FieldCheck(f"trend[{s.get('name')}]", f"stated={data['stated_trend']}", "confirmed" if ok else "conflict",
                                         f"recomputed from extracted numbers: {computed}"))
    return rep


def validate_diagram(data: Dict[str, Any], ocr_text: Optional[str]) -> ValidationReport:
    rep = ValidationReport(independent_ocr=ocr_text is not None)
    _check_text(rep, "title", data.get("title"), ocr_text)
    ids = set()
    for n in data.get("nodes") or []:
        ids.add(str(n.get("id")))
        _check_text(rep, "node.label", n.get("label"), ocr_text)
    for e in data.get("edges") or []:
        ok = str(e.get("from")) in ids and str(e.get("to")) in ids
        rep.checks.append(FieldCheck("edge", f"{e.get('from')}->{e.get('to')}", "confirmed" if ok else "conflict",
                                     "both endpoints are extracted nodes" if ok else "edge references a node that was not extracted"))
        _check_text(rep, "edge.label", e.get("label"), ocr_text)
    return rep


def validate_table(data: Dict[str, Any], ocr_text: Optional[str]) -> ValidationReport:
    rep = ValidationReport(independent_ocr=ocr_text is not None)
    header, rows = data.get("header") or [], data.get("rows") or []
    width = len(header) or (len(rows[0]) if rows else 0)
    ragged = [i for i, r in enumerate(rows) if len(r) != width]
    rep.checks.append(FieldCheck("shape", f"{len(rows)}x{width}", "conflict" if ragged else "confirmed",
                                 f"rows with a different length: {ragged[:5]}" if ragged else "all rows have the header's length"))
    for h in header:
        _check_text(rep, "header", h, ocr_text)
    for r in rows[:60]:
        for c in r:
            if str(c).strip():
                _check_text(rep, "cell", c, ocr_text)
    return rep


def diagram_flow_text(data: Dict[str, Any]) -> str:
    """Deterministic reading of validated edges (no model involved): lists connections and, for a DAG, a flow order."""
    nodes = {str(n.get("id")): str(n.get("label") or n.get("id")) for n in data.get("nodes") or []}
    edges = [(str(e.get("from")), str(e.get("to")), e.get("label")) for e in data.get("edges") or []
             if str(e.get("from")) in nodes and str(e.get("to")) in nodes]
    if not edges:
        return "No connections were extracted."
    parts = [f"{nodes[a]} -> {nodes[b]}" + (f" ({lbl})" if lbl else "") for a, b, lbl in edges]
    indeg = {n: 0 for n in nodes}
    for _a, b, _ in edges:
        indeg[b] += 1
    order, queue, adj = [], [n for n, d in indeg.items() if d == 0], {}
    for a, b, _ in edges:
        adj.setdefault(a, []).append(b)
    while queue:
        n = queue.pop(0)
        order.append(n)
        for m in adj.get(n, []):
            indeg[m] -= 1
            if indeg[m] == 0:
                queue.append(m)
    flow = " then ".join(nodes[n] for n in order) if len(order) == len(nodes) else "contains a cycle or loop"
    return "Connections: " + "; ".join(parts) + f". Flow order: {flow}."


def table_to_markdown(data: Dict[str, Any]) -> str:
    header, rows = data.get("header") or [], data.get("rows") or []
    if not header and rows:
        header = [f"col{i + 1}" for i in range(len(rows[0]))]
    out = ["| " + " | ".join(map(str, header)) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


@dataclass
class SpecialistResult:
    kind: str                                  # chart | diagram | table | document | handwriting
    data: Dict[str, Any]
    validation: Optional[ValidationReport] = None
    text: str = ""
    ocr: Optional[OCRResult] = None
    parse_ok: bool = True
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "data": self.data, "text": self.text, "parse_ok": self.parse_ok, "notes": self.notes,
                "validation": self.validation.to_dict() if self.validation else None,
                "ocr": self.ocr.to_dict() if self.ocr else None}


def run_extractor(kind: str, image: Image.Image, model: VisionLanguageModel, ocr_text: Optional[str],
                  call: Optional[Callable[..., Any]] = None) -> SpecialistResult:
    """Run one structured extractor and validate it. ``kind``: chart | diagram | table."""
    prompt, validator = {"chart": (CHART_PROMPT, validate_chart), "diagram": (DIAGRAM_PROMPT, validate_diagram),
                         "table": (TABLE_PROMPT, validate_table)}[kind]
    try:
        r = (call(model, [image], prompt, json_mode=True, purpose=f"extract-{kind}", max_tokens=2048) if call
             else model.generate([image], prompt, json_mode=True, purpose=f"extract-{kind}", max_tokens=2048))
    except VLMError as exc:
        return SpecialistResult(kind, {}, None, "", None, False, [f"extraction failed: {short(str(exc), 200)}"])
    data = extract_json(r.text)
    if not isinstance(data, dict):
        return SpecialistResult(kind, {}, None, short(r.text, 300), None, False, ["model did not return valid JSON"])
    rep = validator(data, ocr_text)
    text = {"chart": lambda: "", "diagram": lambda: diagram_flow_text(data), "table": lambda: table_to_markdown(data)}[kind]()
    return SpecialistResult(kind, data, rep, text)
