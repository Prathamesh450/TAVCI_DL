"""Five output formats combining the selected raw caption with a separate evidence-grounded assessment.

short | detailed | comprehensive | technical | accessibility

* The evidence-grounded section builds every sentence from claims whose status is ``supported`` or ``partial``;
  partial details are grouped under an explicit "Partially supported" label. ``uncertain`` and ``unsupported``
  claims are never asserted; the comprehensive/technical formats list them separately as *not confirmed* /
  *contradicted*.
* An optional writer model may rephrase the allowed claims for fluency. It receives **no image** (so it cannot
  invent visual content) and its output is re-parsed; if it introduces any claim that is not among the allowed
  ones, the writer text is rejected and the deterministic text is used (closed-loop check).
* The selected generator caption is preserved verbatim and labeled as a draft; claim checks never imply that the whole
  paragraph is verified. Output produced with scripted test doubles carries a visible SIMULATED banner.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .claim_verifier import ClaimExtractor, VerifierConfig, importance_rank
from .specialists import SpecialistResult, diagram_flow_text, table_to_markdown
from .text_matching import COLOR_WORDS, TextMatcher, lemma
from .toolbox import Toolbox
from .vision_types import (BudgetExceeded, Claim, ClaimVerdict, K_ACTION, K_ATTRIBUTE, K_COUNT, K_OBJECT, K_RELATION,
                           K_SCENE, K_TEXT, PARTIAL, SUPPORTED, UNCERTAIN, UNSUPPORTED, VLMError)

FORMATS = ("short", "detailed", "comprehensive", "technical", "accessibility")
SIM_BANNER = "[SIMULATED OUTPUT: produced with scripted test doubles, not a real model. Do not cite as a result.]"

_IRREG_PLURAL = {"man": "men", "woman": "women", "person": "people", "child": "children", "foot": "feet", "mouse": "mice"}
_DOUBLE = {"run", "sit", "swim", "jog", "hop", "stop", "get", "put", "cut", "hit", "chat", "wag"}


def plural(noun: str) -> str:
    if noun in _IRREG_PLURAL:
        return _IRREG_PLURAL[noun]
    if noun.endswith(("s", "x", "ch", "sh")):
        return noun + "es"
    if noun.endswith("y") and noun[-2:-1] not in "aeiou":
        return noun[:-1] + "ies"
    return noun + "s"


def ing(v: str) -> str:
    if v.endswith("ing"):
        return v
    if v.endswith("e") and not v.endswith("ee"):
        return v[:-1] + "ing"
    if v in _DOUBLE:
        return v + v[-1] + "ing"
    return v + "ing"


def article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


@dataclass
class RenderInput:
    verdicts: List[ClaimVerdict]
    category: str = "photo"
    ocr_text: str = ""
    specialist: Optional[SpecialistResult] = None
    abstained: bool = False
    caveats: List[str] = field(default_factory=list)
    models: Dict[str, Any] = field(default_factory=dict)
    selected_caption: str = ""
    selected_candidate: str = "original"
    selection_reason: str = ""
    verification: Dict[str, Any] = field(default_factory=dict)

    @property
    def simulated(self) -> bool:
        return any(e.simulated for v in self.verdicts for e in v.evidence) or any(
            bool(m.get("simulated")) for m in self.models.values() if isinstance(m, dict))


# --------------------------------------------------------------------------- #
# Claim groups
# --------------------------------------------------------------------------- #
@dataclass
class _Facts:
    objects: List[Tuple[str, bool, ClaimVerdict]]      # (term, hedged, verdict) in importance order
    attrs: Dict[str, List[str]]
    actions: List[Tuple[str, str]]                     # (subject, verb)
    relations: List[Tuple[str, str, str]]
    scene: List[str]
    texts: List[str]
    counts: Dict[str, int]
    not_confirmed: List[ClaimVerdict]
    contradicted: List[ClaimVerdict]


def is_statable(v: ClaimVerdict) -> bool:
    """May this claim appear in a description? Verified, and either supported, or partial without a standing contradiction
    (a partial claim that independent evidence also contradicts is only usable at its broadened level)."""
    if not v.verified or v.status not in (SUPPORTED, PARTIAL):
        return False
    if v.status == PARTIAL and v.contradiction >= VerifierConfig().tau_contra and not v.broadened_to:
        return False
    return True


def collect(verdicts: Sequence[ClaimVerdict], allow_hedged: bool = True) -> _Facts:
    ok = [v for v in verdicts if is_statable(v)]
    f = _Facts([], {}, [], [], [], [], {}, [v for v in verdicts if v.status == UNCERTAIN],
               [v for v in verdicts if v.status == UNSUPPORTED])
    names: Dict[str, str] = {}
    for v in sorted((v for v in ok if v.claim.kind == K_OBJECT), key=lambda v: importance_rank(v.claim)):
        c = v.claim
        hedged = v.status == PARTIAL and not v.broadened_to
        if hedged and not allow_hedged:
            continue
        term = v.broadened_to if (v.status == PARTIAL and v.broadened_to) else c.value
        names[lemma(c.value)] = term
        if term not in [t for t, _, _ in f.objects]:
            f.objects.append((term, hedged, v))
    for v in ok:
        c = v.claim
        subj = lemma(c.subject)
        if c.kind != K_OBJECT and c.subject and subj not in names and c.kind not in (K_SCENE, K_TEXT):
            continue                                    # attributes/actions of something that is not itself stated
        if v.status == PARTIAL and not allow_hedged:
            continue
        if c.kind == K_ATTRIBUTE:
            f.attrs.setdefault(subj, []).append(c.value)
        elif c.kind == K_ACTION:
            f.actions.append((names.get(subj, c.subject), c.value))
        elif c.kind == K_RELATION and lemma(c.object) in names:
            f.relations.append((names.get(subj, c.subject), c.value, names[lemma(c.object)]))
        elif c.kind == K_SCENE:
            f.scene.append(c.value)
        elif c.kind == K_TEXT:
            f.texts.append(c.value)
        elif c.kind == K_COUNT:
            try:
                f.counts[subj] = int(c.value)
            except ValueError:
                pass
    return f


def _np(term: str, subj_key: str, f: _Facts, hedged: bool = False, definite: bool = False) -> str:
    n = f.counts.get(subj_key)
    attrs = f.attrs.get(subj_key, [])
    attrs = sorted(attrs, key=lambda a: a not in COLOR_WORDS)[:2]
    core = " ".join(attrs + [plural(term) if n else term])
    if n:
        return f"{n} {core}"
    if definite:
        return f"the {core}"
    return f"{article(core)} {core}"


def _joined(items: Sequence[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #
def _sentence_objects(f: _Facts, limit: Optional[int] = None, *, show_hedges: bool = True) -> str:
    phr = []
    for term, hedged, v in f.objects[:limit]:
        p = _np(term, lemma(v.claim.value), f)
        phr.append(("possibly " + p) if hedged and show_hedges else p)
    return _joined(phr)


def _action_sentences(f: _Facts, limit: Optional[int] = None) -> List[str]:
    out = []
    for subj, verb in f.actions[:limit]:
        out.append(f"The {subj} is {ing(verb)}.")
    return out


def _relation_sentences(f: _Facts, limit: Optional[int] = None) -> List[str]:
    return [f"The {a} is {rel} the {b}." for a, rel, b in f.relations[:limit]]


def render_short(inp: RenderInput) -> str:
    f = collect(inp.verdicts, allow_hedged=False)
    if not f.objects and not f.texts:
        return _abstain_text(inp, short=True)
    parts = []
    if f.objects:
        parts.append(_sentence_objects(f, 3))
    s = "A photo showing " + parts[0] if parts and inp.category == "photo" else (parts[0] if parts else "")
    s = s[0].upper() + s[1:] if s else ""
    acts = _action_sentences(f, 1)
    if acts:
        s += ". " + acts[0].rstrip(".")
    if f.scene:
        s += f", {'at' if f.scene[0] in ('beach', 'park') else 'in'} the {f.scene[0]}" if acts else f" ({f.scene[0]})"
    if f.texts:
        s += f'. Text: "{f.texts[0]}"'
    return s.rstrip(".") + "."


def render_detailed(inp: RenderInput) -> str:
    supported = collect([v for v in inp.verdicts if v.verified and v.status == SUPPORTED], allow_hedged=False)
    partial = collect([v for v in inp.verdicts if v.verified and v.status == PARTIAL], allow_hedged=True)

    def describe(facts: _Facts) -> List[str]:
        rows = []
        if facts.objects:
            rows.append("the image shows " + _sentence_objects(facts, show_hedges=False))
        rows += [f"The {subject} is {ing(verb)}" for subject, verb in facts.actions]
        rows += [f"The {subject} is {relation} the {obj}" for subject, relation, obj in facts.relations]
        if facts.scene:
            rows.append(f"the setting is {article(facts.scene[0])} {facts.scene[0]}")
        if facts.texts:
            rows.append("visible text: " + _joined([f'\"{text}\"' for text in facts.texts]))
        return rows

    supported_rows, partial_rows = describe(supported), describe(partial)
    if not supported_rows and not partial_rows:
        return _abstain_text(inp)
    sections = []
    if supported_rows:
        sections.append("Evidence-supported details: " + "; ".join(supported_rows) + ".")
    if partial_rows:
        sections.append("Partially supported details: " + "; ".join(partial_rows) + ".")
    return " ".join(sections)


def _specialist_section(inp: RenderInput) -> List[str]:
    sp = inp.specialist
    if sp is None or not sp.parse_ok:
        return []
    lines = [f"**Structured content ({sp.kind})**"]
    if sp.kind == "table":
        lines.append(sp.text or table_to_markdown(sp.data))
    elif sp.kind == "diagram":
        lines.append(sp.text or diagram_flow_text(sp.data))
    elif sp.kind == "chart":
        d = sp.data
        lines.append(f"Type: {d.get('chart_type', 'unknown')}; title: {d.get('title') or 'not read'}.")
        for s in d.get("series") or []:
            pts = [(p.get("x"), p.get("y")) for p in s.get("points") or [] if isinstance(p, dict)]
            lines.append(f"- {s.get('name')}: " + "; ".join(f"{x}={y if y is not None else '?'}" for x, y in pts))
    if sp.validation is not None:
        frac = sp.validation.confirmed_fraction
        lines.append("Cross-check against independent OCR: " + (f"{frac:.0%} of checkable fields confirmed." if frac is not None
                                                                 else "not performed (no independent OCR)."))
        bad = [c for c in sp.validation.checks if c.status == "conflict"]
        for c in bad[:5]:
            lines.append(f"- CONFLICT in {c.field}: {c.note}")
    return lines


def render_comprehensive(inp: RenderInput) -> str:
    f = collect(inp.verdicts, allow_hedged=True)
    out = ["**Overview**", render_detailed(inp), ""]
    if f.attrs:
        out += ["**Objects and attributes**"]
        for term, hedged, v in f.objects:
            a = f.attrs.get(lemma(v.claim.value), [])
            out.append(f"- {term}{' (not fully confirmed)' if hedged else ''}" + (f": {', '.join(a)}" if a else ""))
        out.append("")
    if inp.ocr_text.strip():
        out += ["**Text read from the image (OCR)**", inp.ocr_text.strip()[:1500], ""]
    sec = _specialist_section(inp)
    if sec:
        out += sec + [""]
    if f.not_confirmed:
        out += ["**Mentioned by the first-pass description but not confirmed** (left out of the description above)"]
        out += [f"- {v.claim.text}" for v in f.not_confirmed]
        out.append("")
    if f.contradicted:
        out += ["**Contradicted by independent evidence** (excluded)"]
        out += [f"- {v.claim.text}" for v in f.contradicted]
        out.append("")
    out += ["**Limitations**"] + [f"- {c}" for c in (inp.caveats or ["Support values are uncalibrated evidence strengths, not probabilities."])]
    return "\n".join(out)


def render_technical(inp: RenderInput) -> str:
    rows = ["| id | kind | claim | status | support | contradiction | independent families | regions (x0,y0,x1,y1) |",
            "|---|---|---|---|---|---|---|---|"]
    for v in inp.verdicts:
        fams = sorted({e.family for e in v.evidence if e.independent and e.direction != 0})
        regs = "; ".join(",".join(str(int(x)) for x in r.to_list()) for r in v.regions()[:3]) or "-"
        rows.append(f"| {v.claim.id} | {v.claim.kind} | {v.claim.text} | {v.status}{'' if v.verified else ' (unverified)'} | "
                    f"{v.support:.2f} | {v.contradiction:.2f} | {', '.join(fams) or '-'} | {regs} |")
    head = [f"Task category: {inp.category}", "Support/contradiction are uncalibrated evidence strengths, not probabilities.", ""]
    models = [f"- {role}: {m.get('model_id', m.get('name', '?'))}{' [SIMULATED]' if m.get('simulated') else ''}"
              f"{' [remote]' if m.get('remote') else ''}" for role, m in inp.models.items() if isinstance(m, dict)]
    return "\n".join(head + rows + (["", "Models:"] + models if models else []) + ([""] + _specialist_section(inp) if inp.specialist else []))


def render_accessibility(inp: RenderInput) -> str:
    f = collect(inp.verdicts, allow_hedged=False)
    if not (f.objects or f.texts):
        return "Alt text: Image content could not be reliably described.\n\nLong description: " + _abstain_text(inp)
    alt = render_short(inp)
    alt = alt.replace("A photo showing ", "").rstrip(".")
    alt = (alt[:122] + "...") if len(alt) > 125 else alt
    long = [render_detailed(RenderInput([v for v in inp.verdicts if v.status == SUPPORTED], inp.category, inp.ocr_text,
                                        inp.specialist, inp.abstained, inp.caveats, inp.models))]
    if inp.ocr_text.strip() and not f.texts:
        long.append("Text in the image reads: " + inp.ocr_text.strip().replace("\n", " ")[:400])
    omitted = sum(1 for v in inp.verdicts if v.status in (UNCERTAIN, UNSUPPORTED))
    if omitted:
        long.append(f"{omitted} further detail(s) could not be confirmed and are not described.")
    return f"Alt text: {alt}\n\nLong description: {' '.join(long)}"


def _abstain_text(inp: RenderInput, short: bool = False) -> str:
    n_unc = sum(1 for v in inp.verdicts if v.status != SUPPORTED)
    if short:
        return "Unable to describe this image reliably."
    return ("I could not confirm enough of this image against independent evidence to describe it reliably"
            + (f" ({n_unc} candidate details were unverified)." if inp.verdicts else "."))


RENDERERS = {"short": render_short, "detailed": render_detailed, "comprehensive": render_comprehensive,
             "technical": render_technical, "accessibility": render_accessibility}


def render(inp: RenderInput, fmt: str = "detailed") -> str:
    if fmt not in RENDERERS:
        raise ValueError(f"unknown format {fmt!r}; choose from {FORMATS}")
    text = RENDERERS[fmt](inp)
    if inp.selected_caption:
        key = inp.selected_candidate or "original"
        origin = "original image" if key == "original" else f"enhanced candidate `{key}`"
        generator = inp.models.get("generator", {}) if isinstance(inp.models, dict) else {}
        model = (generator.get("model_id") or generator.get("name") or "configured generator") if isinstance(generator, dict) else "configured generator"
        provider = generator.get("provider") or generator.get("kind") if isinstance(generator, dict) else "local/configured"
        independent = inp.verification.get("level") == "independent_vlm"
        status = ("An independent verifier was available for claim-level checks; this complete caption is not independently verified."
                  if independent else "No independent verifier was available; this is an unverified model-generated draft.")
        evidence_lines = ["**Evidence assessment**"]
        evidence_lines.append("- Independent verifier: " + ("available for claim-level checks" if independent else "unavailable"))
        verification_statement = str(inp.verification.get("statement") or "")
        statement_lower = verification_statement.casefold()
        repeats_verifier_status = ("independent verifier" in statement_lower and
                                   ((not independent and "no independent verifier" in statement_lower) or independent))
        if verification_statement and not repeats_verifier_status:
            evidence_lines.append("- Verification limitation: " + verification_statement)
        groups = (("Supported", lambda v: v.verified and v.status == SUPPORTED),
                  ("Partially supported", lambda v: v.verified and v.status == PARTIAL),
                  ("Uncertain / unverified", lambda v: not v.verified or v.status == UNCERTAIN),
                  ("Contradicted", lambda v: v.verified and v.status == UNSUPPORTED))
        for label, predicate in groups:
            rows = [v for v in inp.verdicts if predicate(v)]
            phrases = "; ".join(v.claim.text for v in rows[:12])
            evidence_lines.append(f"- {label}: {len(rows)}" + (f" ({phrases})" if phrases else ""))
        evidence_lines.extend(f"- Limitation: {c}" for c in inp.caveats[:3])
        text = (f"**Selected model-generated caption**  \nCandidate: `{key}` ({origin})  \n"
                f"Generator: {model} ({provider})  \n{status}  \n"
                f"Selection: {inp.selection_reason or 'selection reason not recorded'}\n\n"
                f"> {inp.selected_caption.replace(chr(10), chr(10) + '> ')}\n\n"
                f"{chr(10).join(evidence_lines)}\n\n"
                f"**Evidence-grounded description ({fmt})**\n{text}")
    return f"{SIM_BANNER}\n{text}" if inp.simulated else text


# --------------------------------------------------------------------------- #
# Optional writer model + closed-loop check
# --------------------------------------------------------------------------- #
def novel_claims(text: str, allowed: Sequence[Claim], matcher: Optional[TextMatcher] = None) -> List[Claim]:
    """Claims present in ``text`` that are not covered by ``allowed`` (same kind, matching value, or a number match)."""
    m = matcher or TextMatcher()
    out = []
    for c in ClaimExtractor().extract(text):
        pool = [a for a in allowed if a.kind == c.kind]
        if c.kind in (K_OBJECT, K_ATTRIBUTE, K_ACTION, K_SCENE):
            ok = any(m.agreement(c.value, a.value) >= 0.8 or m.agreement(a.value, c.value) >= 0.8 for a in pool)
            if c.kind == K_OBJECT and not ok:       # a broader term for an allowed object is fine ("weapon" for "katana")
                ok = any(m.agreement(a.value, c.value) >= 0.5 for a in pool)
        elif c.kind == K_COUNT:
            ok = any(a.value == c.value and lemma(a.subject) == lemma(c.subject) for a in pool)
        elif c.kind == K_TEXT:
            ok = any(a.value.lower() == c.value.lower() for a in pool)
        else:   # relations: the same relation word between the same two things
            ok = any(a.value == c.value and lemma(a.subject) == lemma(c.subject) and lemma(a.object) == lemma(c.object) for a in pool)
        if not ok:
            out.append(c)
    return out


WRITER_PROMPT = ("Rewrite the following verified facts as a {style}. Use ONLY these facts. Do not add any object, colour, "
                 "action, location, count, text, or relationship that is not listed. If a fact says 'possibly', keep the hedge. "
                 "Do not mention that you were given facts.\n\nFacts (JSON):\n{facts}")
_STYLE = {"short": "single plain sentence of at most 25 words", "detailed": "short descriptive paragraph",
          "comprehensive": "structured description with a sentence per fact", "technical": "neutral technical description",
          "accessibility": "alt text (<=125 characters) followed by a plain-language long description"}


def render_with_writer(inp: RenderInput, fmt: str, toolbox: Toolbox) -> Tuple[str, Dict[str, Any]]:
    """Fluent text from a writer model, accepted only if it adds nothing new. Returns (text, audit)."""
    det = render(inp, fmt)
    if inp.selected_caption:
        return det, {"used_writer": False,
                     "reason": "writer rewrite skipped so the selected candidate caption and its provenance remain visible",
                     "novel": []}
    f = collect(inp.verdicts, allow_hedged=True)
    allowed = [v.claim for v in inp.verdicts if is_statable(v)]
    facts = {"objects": [{"term": t, "hedged": h} for t, h, _ in f.objects], "attributes": f.attrs, "actions": f.actions,
             "relations": f.relations, "scene": f.scene, "text": f.texts, "counts": f.counts}
    audit: Dict[str, Any] = {"used_writer": False, "reason": "", "novel": []}
    if not allowed:
        audit["reason"] = "no verified claims to rephrase"
        return det, audit
    try:
        resp = toolbox.call(toolbox.generator, [], WRITER_PROMPT.format(style=_STYLE[fmt], facts=json.dumps(facts)), stage="writer",
                            max_tokens=500, temperature=0.2, purpose="write")
    except (VLMError, BudgetExceeded) as e:
        audit["reason"] = f"writer unavailable: {e}"
        return det, audit
    text = resp.text.strip()
    novel = novel_claims(text, allowed)
    audit["novel"] = [c.text for c in novel]
    if novel or not text:
        audit["reason"] = "writer output introduced unverified content; deterministic text used"
        return det, audit
    audit.update(used_writer=True, reason="writer output passed the closed-loop check")
    return (f"{SIM_BANNER}\n{text}" if inp.simulated else text), audit
