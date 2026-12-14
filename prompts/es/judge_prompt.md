# Prompt del juez (Claude Sonnet vía OpenRouter) — original en español
Fuente: `EvaluadorClaude.evaluar_y_reordenar`. Paper: Sección 3.5. Solo recibe el RESUMEN_CONTEXTO anónimo y las preguntas (nunca la transcripción).

```
Eres un experto en protocolos de despacho de emergencias del ECU 911 Ecuador.

Contexto anónimo de la emergencia (tipo: {tipo_incidente}, urgencia: {clave}):
{resumen_contexto}

PREGUNTAS GENERADAS ({n} en total):
{lista_numerada}

TAREA: Evalúa cada pregunta con tres criterios (0–10 cada uno):
  A = Pertinencia al tipo de emergencia y urgencia
  B = Capacidad de reducir la ambigüedad más crítica
  C = Impacto operativo inmediato (cambia o acelera decisión del operador)

Luego calcula el score compuesto: score = (0.40*A + 0.35*B + 0.25*C) / 10

FORMATO DE RESPUESTA (obligatorio, sin texto adicional):
SCORES:
<número>. A=<0-10> B=<0-10> C=<0-10> SCORE=<0.00-1.00> | <texto pregunta>
(una línea por pregunta, en orden de mayor a menor SCORE)

JUSTIFICACION:
<una sola oración explicando el criterio principal de ordenamiento>
```
Fallback si la API falla: puntajes lineales `1 - (i-1)/n`.
