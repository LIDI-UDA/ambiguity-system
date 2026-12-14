# Privacy, anonymity and ethics

## What is (not) in this repository
| Item | Published? | Reason |
|---|---|---|
| ECU 911 transcripts and any file with transcript text (turn tables, annotation samples, per-question CSV outputs) | **No** | Contain names, street names, house references |
| Source code, prompts (ES/EN), analysis scripts | Yes | No personal data |
| `data/synthetic_conversations.csv` | Yes | Invented conversations |
| Aggregate figures (Figs. 2-8) | Yes | Aggregates only |
| Internal infrastructure address, API keys | **No** | Replaced by environment variables (`.env.example`) |

## Data-flow guarantees implemented in the code
1. Raw transcripts are read only by the local detector and the **on-premise** GPT-OSS 20B model.
2. The external judge (Claude via OpenRouter) receives only the model-written, anonymised `RESUMEN_CONTEXTO` and the generated questions.
3. `scripts/check_no_sensitive_data.py` (and the CI workflow) fail when a non-allow-listed CSV, an internal IP, an API key or an absolute path is committed.

## Known limitation
The anonymous summary is produced by an LLM instructed not to include names, addresses, phone or ID numbers; this is a **mitigation, not a formal guarantee**. Before using a third-party judge on new data, audit a sample of summaries for leakage or use a de-identification step.

## Before you push
```
python scripts/check_no_sensitive_data.py
git status        # nothing under outputs/ or private/
```
If real data was ever committed, rewriting history is required (`git filter-repo`) and any exposed key must be revoked.
