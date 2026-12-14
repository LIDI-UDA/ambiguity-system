# Prompt de usuario — preguntas contextuales (original en español)
Fuente: `ModuloGenerativo.generar_preguntas_contextuales`. Paper: Sección 3.4.
**Privacidad:** este prompt contiene hasta 4 turnos del alertante en texto crudo; solo se envía al modelo LOCAL (on-premise). Nunca se envía a la API externa.

```
Conversación de emergencia — Código: {codigo}
Tipo de incidente: {tipo_incidente} | Clave: {CLAVE}

KPI de ambigüedad: {kpi:.4f}  ({rango_kpi})
Tipos presentes en la conversación: {tipos_desc}

─── Turnos del alertante con ambigüedades detectadas ───
[Alertante] "{texto_turno}"
  → Tipos de ambigüedad: {tipos_turno}
(... hasta 4 turnos)

Genera {n_preg} preguntas aclaratorias ESPECÍFICAS que resuelvan cada tipo de ambigüedad detectada en los fragmentos anteriores. Prioriza las ambigüedades más frecuentes.
```
Parámetros: temperatura 0.7, `max_tokens` 1500.
