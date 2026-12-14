# Corpus schema (`RUTA_CONVERSACIONES` / `--input`)

One row per turn, UTF-8, comma-separated.

| Column | Type | Description |
|---|---|---|
| `codigo` | string | Conversation identifier (use a random pseudonym, never the real incident number) |
| `rol` | `A` / `O` | `A` = caller (alertante), `O` = operator |
| `orden` | int | Turn index within the conversation |
| `texto` | string | Transcript; already lower-case, no punctuation, no diacritics |
| `clave` | `verde` / `amarilla` / `naranja` / `roja` | Urgency key (green/yellow/orange/red) |
| `tipo_incidente` | string | Citizen Security, Health, Traffic, Accident, Municipal, Military … (Spanish labels in code) |
| `info_caso` | string | Case metadata (not used by the detector) |

## De-identification checklist before sharing any excerpt
1. Replace personal names, street/neighbourhood names, plate numbers, phone and ID numbers with placeholders.
2. Replace `codigo` with random identifiers.
3. Get approval from the data owner (ECU 911) and your ethics committee.
