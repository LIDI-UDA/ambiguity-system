# Contextual-question user prompt — English translation
Deployed version: `prompts/es/user_prompt_contextual.md`. Sent to the on-premise model only.

```
Emergency conversation — Code: {code}
Incident type: {incident_type} | Key: {KEY}

Ambiguity KPI: {kpi:.4f}  ({kpi_range})
Types present in the conversation: {types_desc}

--- Caller turns with detected ambiguities ---
[Caller] "{turn_text}"
  -> Ambiguity types: {turn_types}
(... up to 4 turns)

Generate {n_q} SPECIFIC clarifying questions that resolve each type of ambiguity detected in the fragments above. Prioritise the most frequent ambiguities.
```
