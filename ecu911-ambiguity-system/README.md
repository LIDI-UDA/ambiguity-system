# Ambiguity Reduction in Emergency Dispatch — ECU 911 pipeline

Companion repository of the article **"Ambiguity Reduction in Emergency Dispatch"**
(E. Siguenza, M. Orellana, J. L. Zambrano-Martinez; LIDI, Universidad del Azuay, Ecuador), submitted to the *Journal of the Brazilian Computer Society*.

A decision-support pipeline that (1) detects underspecification cues in emergency-call transcripts with a transparent rule-based detector, (2) turns their density into a logarithmic ambiguity index (KPI) and a *question budget*, (3) generates clarifying questions with a **locally hosted** GPT-OSS 20B, and (4) ranks them without human references by fusing an LLM judge (Claude Sonnet) and an mBERT similarity score.

> **Privacy first.** The ECU 911 transcripts are confidential and are **not** included. Only code, prompts, aggregate figures and a fully synthetic demo corpus are published. See [`docs/PRIVACY_AND_ETHICS.md`](docs/PRIVACY_AND_ETHICS.md).

## Repository ↔ article map

| Article element | Where in this repo |
|---|---|
| §3 Methodology, Fig. 1 (SPEM/CRISP-DM), Fig. 5 (architecture) | `src/sistema_ecu911.py`, `paper/Figures/Fig1_SPEM.pdf`, `analysis/make_fig5.py` |
| §3.1 Corpus, Fig. 2 | `analysis/run_audit.py` → `analysis/make_figures.py` |
| §3.2–3.3 Cue detector (Table 1), KPI (Eqs. 2–3, Table 2) | `analysis/detector.py` (import-safe re-implementation), `src/sistema_ecu911.py` (`PATRONES_LEXICOS`, `RANGOS_KPI`) |
| §3.4 Generation, prompts | `prompts/es/` (deployed), `prompts/en/` (translation) |
| §3.5 Dual evaluation and fusion (Eq. S^F = 0.65·s̃_C + 0.35·s̃_B) | `src/sistema_ecu911.py` (`EvaluadorClaude`, `EvaluadorBERT`, `FusionEvaluadores`) |
| §4.1–4.3 Descriptives, audit, robustness (Tables 4, 5, 7; Figs. 3, 4, 8) | `analysis/run_audit.py` (`results.json`), `analysis/make_figures.py` |
| §4.5 Quality of ranked questions (Tables 8–9; Figs. 6–7) | `analysis/question_level_analysis.py` on `preguntas_ranking_fusion.csv`; Figs. 6–7 values are the authors' reported aggregates |
| §6 Future work: annotation study | `annotation/`, `analysis/make_annotation_sample.py` |
| Full manuscript | `paper/sbcreviews-en.tex`, `paper/bibliography.bib` |

## Quick start (synthetic data, no API needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m spacy download es_core_news_md

pytest -q                                   # unit tests
python analysis/run_audit.py --input data/synthetic_conversations.csv --outdir outputs/audit
python analysis/make_figures.py --audit-dir outputs/audit --outdir outputs/figures
python analysis/make_fig5.py --outdir outputs/figures
```

## Full pipeline (needs your own corpus + models)

```bash
cp .env.example .env     # edit; export the variables (e.g. `set -a; source .env; set +a`)
# 1) serve GPT-OSS 20B locally behind an OpenAI-compatible endpoint (vLLM, Ollama, ...)
# 2) set OPENROUTER_API_KEY for the judge
python src/sistema_ecu911.py --input /path/to/private_corpus.csv --outdir outputs --sem 42
#   options: --demo_uno (single conversation), --start N --end M (slice of conversations)
```
Outputs (in `outputs/`, git-ignored): 7 CSV tables (`resumen_conversaciones`, `turnos_ambiguedad`, `preguntas_genericas`, `preguntas_contextuales`, `preguntas_ordenadas_relevancia`, `preguntas_ranking_bert`, `preguntas_ranking_fusion`) and 2 JSON files (`preguntas_generadas.json`, `estadisticas_corpus.json`) — the "nine output files" of §4.

Then, for Table 8–9–style statistics with bootstrap CIs and fusion-weight sensitivity:
```bash
python analysis/question_level_analysis.py outputs/preguntas_ranking_fusion.csv outputs/question_level
```

### Changes w.r.t. the original distribution
- Removed the hard-coded internal server address (default is now `http://localhost:8000/v1`) and the API-key placeholder; configuration is by environment variables only.
- Removed the hard-wired `convs[100:150]` slice: all conversations are processed by default (`--start/--end` to slice).
- Added `--input` and `--outdir`. The detector, KPI, ranges, prompts and fusion weights are **unchanged**, so published behaviour is preserved.

## Known limitations (also discussed in the article, §4.2 and §6)
- The released detector flags discourse markers such as *"ya"* and verbless fragments (Spanish is pro-drop); `run_audit.py` reports the effect of these two refinements (Table 7) without changing the released rules.
- No human gold standard yet; scores are reference-free proxies (LLM judge + mBERT).
- The anonymous summary sent to the external judge is LLM-generated; this is a mitigation, not a formal privacy guarantee.
- Authorship in the original script header ("Alexander Siguenza") and manual differs from the article (Edwin Siguenza): please confirm and harmonise before publishing.

## Building the paper
`paper/` needs the SBC class `sbcreviews-2025.cls` (+ `sectsty.sty`, `apalike-sol.bst`, `aas_macros.sty`) from the journal's template, and XeLaTeX:
```bash
cd paper && xelatex sbcreviews-en && bibtex sbcreviews-en && xelatex sbcreviews-en && xelatex sbcreviews-en
```

## Citation
See [`CITATION.cff`](CITATION.cff). Licence: MIT for code/prompts/synthetic data ([`LICENSE`](LICENSE)); the corpus is not licensed for release.
