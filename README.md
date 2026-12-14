# Ambiguity Reduction in Emergency Dispatch — ECU 911 pipeline

A decision-support pipeline that (1) detects underspecification cues in emergency-call transcripts with a transparent rule-based detector, (2) turns their density into a logarithmic ambiguity index (KPI) and a *question budget*, (3) generates clarifying questions with a **locally hosted** GPT-OSS 20B, and (4) ranks them without human references by fusing an LLM judge (Claude Sonnet) and an mBERT similarity score.

> **Privacy first.** The ECU 911 transcripts are confidential and are **not** included. Only code, prompts, aggregate figures and a fully synthetic demo corpus are published. See [`docs/PRIVACY_AND_ETHICS.md`](docs/PRIVACY_AND_ETHICS.md).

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

Licence: MIT for code/prompts/synthetic data ([`LICENSE`](LICENSE)); the corpus is not licensed for release.
