# Prompts (Paper Section 3.4–3.5)

| File (ES = deployed, EN = translation) | Used by | Receives raw transcript text? |
|---|---|---|
| `system_prompt.md` | local GPT-OSS 20B | no |
| `user_prompt_contextual.md` | local GPT-OSS 20B | **yes (≤4 caller turns) — on-premise only** |
| `user_prompt_generic.md` | local GPT-OSS 20B (not evaluated in the paper) | no |
| `judge_prompt.md` | Claude Sonnet (external API) | **no — anonymous summary + questions only** |
