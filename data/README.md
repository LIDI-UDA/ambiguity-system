# Data

**The ECU 911 corpus (935 conversations; 357 retained) is NOT distributed.** It contains personal names, street names and house references from real emergency calls and is protected by confidentiality agreements and research-ethics rules (see paper, *Availability* statement).

This folder only holds:
- `synthetic_conversations.csv` — 8 fully invented conversations (46 turns) with the same schema, for smoke tests and demos. Any resemblance to real events is coincidental.
- `SCHEMA.md` — column definitions, so that authorised researchers can plug in their own data.

Do **not** place real data in this folder: `.gitignore` blocks it, and `scripts/check_no_sensitive_data.py` (also run in CI) fails if a non-allow-listed CSV appears.
