"""Rule-based underspecification-cue detector and ambiguity index (KPI).

This module re-implements, in an import-safe way (no LLM or API dependency), the
deterministic stage of ``src/sistema_ecu911.py`` (Section 3.2-3.3 of the paper).
The *released* rules are reproduced exactly; optional switches expose the
refinements audited in Section 4.2 (they are NOT used for the paper's generation
stage).
"""
import math
import re

# ---- lexical patterns (identical to PATRONES_LEXICOS in src/sistema_ecu911.py)
PATTERNS = {
    "deixis": [r"\baqui\b", r"\bah[ií]\b", r"\ball[aá]\b", r"\bac[aá]\b", r"\bpor\s+aqui\b",
               r"\bpor\s+alla\b", r"\beste\s+lugar\b", r"\bmi\s+casa\b", r"\bmi\s+domicilio\b",
               r"\bpor\s+mi\s+casa\b"],
    "vaguedad": [r"\balgo\b", r"\balguien\b", r"\bunos?\b", r"\balgunas?\b", r"\bvarios?\b",
                 r"\bcierto\b", r"\bciertos?\b", r"\bcomo\s+que\b", r"\bmedio\b",
                 r"\bmas\s+o\s+menos\b", r"\bno\s+se\b", r"\bno\s+sé\b"],
    "incertidumbre": [r"\bcreo\b", r"\bpienso\b", r"\bme\s+parece\b", r"\bparece\b", r"\btal\s+vez\b",
                      r"\bquiz[aá]\b", r"\bposiblemente\b", r"\bprobablemente\b", r"\bdebe\s+ser\b"],
    "tiempo_vago": [r"\bahorita\b", r"\breci[eé]n\b", r"\bhace\s+rato\b", r"\bhace\s+un\s+rato\b",
                    r"\bya\b", r"\ben\s+un\s+momento\b", r"\bdesde\s+hace\b", r"\bhace\s+poco\b"],
    "ubi_incompleta": [r"\bno\s+se\s+la\s+direcci[oó]n\b", r"\bno\s+recuerdo\s+la\s+direcci[oó]n\b",
                       r"\bno\s+se\s+la\s+ubicaci[oó]n\b", r"\bno\s+se\s+d[oó]nde\b",
                       r"\bpor\s+aqu[ií]\b", r"\bpor\s+all[aá]\b"],
}
SYNTACTIC = {"prep": ["con", "en", "de", "por", "para"],
             "mod": ["antes", "despues", "mientras", "cuando"],
             "pron": ["el", "ella", "eso", "esto", "esa", "ese"],
             "coord": ["y", "o"]}
SYN_KEYS = ["sin_sujeto", "preposicion_ambigua", "modificador_temporal", "pronombre_ambiguo",
            "coordinacion_ambigua"]
LEX_KEYS = list(PATTERNS)

# ---- KPI ranges (Table 2): name, low, high, extra generic, max contextual
RANGES = [("No ambiguity", 0.0, 0.10, 0, 2), ("Low", 0.10, 0.30, 1, 5), ("Medium", 0.30, 0.55, 2, 8),
          ("High", 0.55, 0.80, 3, 11), ("Critical", 0.80, 1.01, 4, 15)]
ALPHA = 20.0


def normalize(s):
    """Same normalisation as the pipeline: lower-case, drop digits and punctuation."""
    s = str(s).lower()
    s = re.sub(r"\d+", " ", s)
    s = re.sub(r"[^\wáéíóúüñ\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def kpi(total_cues, caller_words, alpha=ALPHA):
    """Eq. (2)-(3): logarithmic index of the cue density, capped at 1."""
    if caller_words <= 0:
        return 0.0
    return min(math.log1p(total_cues / caller_words * alpha) / math.log1p(alpha), 1.0)


def kpi_range(value):
    for name, lo, hi, _, _ in RANGES:
        if lo <= value < hi:
            return name
    return RANGES[-1][0]


def syntactic_cues(doc):
    """Syntactic rules of Table 1 (every occurrence counts, as in the pipeline)."""
    out = []
    if not any(t.dep_ == "nsubj" for t in doc) and len(doc) > 3:
        out.append("sin_sujeto")
    for t in doc:
        if t.pos_ == "ADP" and t.text in SYNTACTIC["prep"] and len(list(t.children)) > 1:
            out.append("preposicion_ambigua")
    for t in doc:
        if t.text in SYNTACTIC["mod"]:
            out.append("modificador_temporal")
    for t in doc:
        if t.pos_ == "PRON" and t.text in SYNTACTIC["pron"]:
            out.append("pronombre_ambiguo")
    for t in doc:
        if t.dep_ == "cc" and t.text in SYNTACTIC["coord"] and t.head.pos_ in ("NOUN", "VERB"):
            out.append("coordinacion_ambigua")
    return out


def analyze_turn(text, nlp):
    """Return per-turn cue counts plus the two flags used by the audit (Section 4.2)."""
    norm = normalize(text)
    doc = nlp(norm)
    syn = syntactic_cues(doc)
    rec = {f"sint_{k}": syn.count(k) for k in SYN_KEYS}
    for cat, pats in PATTERNS.items():
        rec[f"lex_{cat}"] = sum(1 for p in pats if re.search(p, norm))
    rec["amb_score"] = len(syn) + sum(rec[f"lex_{c}"] for c in LEX_KEYS)
    rec["is_amb"] = int(rec["amb_score"] > 0)
    rec["verbless"] = int(not any(t.pos_ in ("VERB", "AUX") for t in doc))
    rec["has_ya"] = int(bool(re.search(r"\bya\b", norm)))
    rec["n_words"] = len(str(text).split())
    return rec
