# Judge prompt (Claude Sonnet via OpenRouter) — English translation
Deployed version: `prompts/es/judge_prompt.md`. Receives only the anonymous summary and the questions.

```
You are an expert in emergency-dispatch protocols of ECU 911 Ecuador.

Anonymous emergency context (type: {incident_type}, urgency: {key}):
{context_summary}

GENERATED QUESTIONS ({n} in total):
{numbered_list}

TASK: Rate each question on three criteria (0-10 each):
  A = Relevance to the emergency type and urgency
  B = Ability to reduce the most critical ambiguity
  C = Immediate operational impact (changes or speeds up the operator's decision)

Then compute the composite score: score = (0.40*A + 0.35*B + 0.25*C) / 10

RESPONSE FORMAT (mandatory, no additional text):
SCORES:
<number>. A=<0-10> B=<0-10> C=<0-10> SCORE=<0.00-1.00> | <question text>
(one line per question, from highest to lowest SCORE)

JUSTIFICACION:
<a single sentence explaining the main ordering criterion>
```
Fallback if the API fails: linear scores `1 - (i-1)/n`.
