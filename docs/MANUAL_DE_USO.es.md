> **Nota:** este manual proviene de la distribución original; en este repositorio use `python src/sistema_ecu911.py --input data/synthetic_conversations.csv --outdir outputs --demo_uno`. La IP interna por defecto fue reemplazada por `http://localhost:8000/v1`; configure todo por variables de entorno (`.env.example`). Las salidas se escriben en `outputs/` (ignorado por Git).

# Manual de uso — Sistema de generación de preguntas aclaratorias ECU 911 (v3)

**Archivo principal:** `src/sistema_ecu911.py`
**Autor:** Alexander Siguenza
**Metodología:** CRISP-DM / SPEM 2.0

Este manual sirve para ejecutar el programa en cualquier equipo (Windows, Linux o macOS), partiendo de cero.

---

## 1. Qué hace el programa

El sistema lee un corpus de conversaciones del ECU 911 (operador y alertante), detecta dónde el alertante habla con ambigüedad y genera preguntas aclaratorias que el operador podría usar para obtener la información que falta. Luego puntúa esas preguntas con dos evaluadores independientes y los fusiona en un ranking final.

El flujo tiene seis etapas encadenadas:

| Fase | Nombre | Qué hace | Tecnología |
|------|--------|----------|------------|
| 1 | Comprensión de datos | Carga el CSV, valida columnas, calcula estadísticas del corpus | pandas |
| 2 | Preparación de datos | Limpia el texto, analiza sintaxis, detecta ambigüedad léxica + sintáctica y calcula el **KPI de ambigüedad** | spaCy |
| 3 | Modelado (generativo) | Genera N preguntas aclaratorias según el KPI y la clave de urgencia | GPT-OSS (servidor externo) |
| 3b | Evaluación Claude | Reordena las preguntas con un juez razonado (pertinencia, reducción de ambigüedad, impacto) | Claude Sonnet vía OpenRouter |
| 3c | Evaluación BERT | Puntúa cada pregunta por similitud coseno con el resumen del contexto | transformers + torch |
| 3d | Fusión | Combina los scores de Claude (0.65) y BERT (0.35) en un score final | numpy |

El número de preguntas no es fijo: depende del **KPI de ambigüedad** de la conversación y de la **clave de urgencia** (verde, amarilla, naranja, roja). A más ambigüedad y más urgencia, más preguntas.

---

## 2. Lista de todo lo necesario para correr el programa

### 2.1 Software base

- **Python 3.10 o superior** (probado con 3.13).
- **pip** actualizado.
- **Conexión a internet** para: (a) llamar a la API de Claude vía OpenRouter, y (b) descargar el modelo BERT la primera vez.

### 2.2 Librerías de Python

Todas se instalan con `requirements.txt` (ver sección 3). Para qué sirve cada una:

| Librería | Para qué |
|----------|----------|
| `numpy` | Cálculo numérico, promedios, fusión de scores |
| `pandas` | Lectura del CSV y exportación de resultados |
| `spacy` | Análisis sintáctico y detección de ambigüedad |
| `openai` | Cliente para hablar con el servidor GPT-OSS |
| `requests` | Llamadas HTTP a la API de Claude |
| `scikit-learn` | Similitud coseno del evaluador BERT |
| `transformers` | Modelo BERT (tokenizer + encoder) |
| `torch` | Backend de tensores para BERT |

> El programa crea el evaluador BERT al arrancar. Si `transformers` y `torch` no están instalados, **se detiene con un error antes de procesar nada**. No son opcionales.

### 2.3 Modelos

- **Modelo de spaCy `es_core_news_md`** (~40 MB). Se instala con `python -m spacy download es_core_news_md`. Si falta, el programa intenta descargarlo solo.
- **Modelo BERT `bert-base-multilingual-cased`** (~400–700 MB). Se descarga automáticamente de Hugging Face en la primera ejecución y queda en caché. Requiere internet esa primera vez.

### 2.4 Datos de entrada

- El archivo **`conv_seleccionadas.csv`** (incluido en esta carpeta). El programa lo busca automáticamente junto al script. Debe tener las columnas: `codigo, rol, orden, texto, clave, tipo_incidente, info_caso` (ver sección 5).

### 2.5 Servicios externos (cada usuario debe configurarlos)

- **Un servidor GPT-OSS accesible por HTTP.** El programa usa un cliente compatible con la API de OpenAI. Necesitas un servidor que exponga un modelo (por ejemplo con vLLM, Ollama u otro motor compatible). Configura su dirección antes de ejecutar (sección 4.1). Sin servidor, la fase de generación devuelve preguntas vacías.
- **Una API Key de OpenRouter** para usar Claude como juez. Crea una cuenta en `https://openrouter.ai`, genera tu key y configúrala (sección 4.1). Si falta o falla, la evaluación de Claude usa un respaldo lineal en lugar de juicio real.

### 2.6 Hardware

- No requiere GPU. BERT corre en CPU si no detecta CUDA (más lento pero funciona). Si hay GPU NVIDIA con CUDA, la usa automáticamente.
- Mínimo recomendado: **8 GB de RAM**.
- Espacio en disco: **~2 GB libres** (modelo BERT + dependencias + salidas).

---

## 3. Instalación paso a paso

Abre una terminal **dentro de esta carpeta** (la que contiene `src/sistema_ecu911.py`).

### Windows (PowerShell)

```powershell
# 1. Crear el entorno virtual
python -m venv venv

# 2. Activarlo
.\venv\Scripts\Activate.ps1

# 3. Instalar las dependencias
pip install -r requirements.txt

# 4. Descargar el modelo de spaCy en español
python -m spacy download es_core_news_md
```

### Linux / macOS (bash)

```bash
# 1. Crear el entorno virtual
python3 -m venv venv

# 2. Activarlo
source venv/bin/activate

# 3. Instalar las dependencias
pip install -r requirements.txt

# 4. Descargar el modelo de spaCy en español
python -m spacy download es_core_news_md
```

> Si `pip install torch` falla o quieres una versión específica (CPU o CUDA), sigue las instrucciones de `https://pytorch.org/get-started/locally/` para tu sistema.

---

## 4. Configuración antes de ejecutar

### 4.1 Servidor GPT-OSS y API Key de Claude

Hay dos formas de configurarlos. Elige una.

**Opción A — Variables de entorno (recomendada, no toca el código):**

Windows (PowerShell):
```powershell
$env:GPT_OSS_URL    = "http://DIRECCION_DE_TU_SERVIDOR:PUERTO/v1"
$env:GPT_OSS_MODEL  = "nombre-de-tu-modelo"
$env:OPENROUTER_API_KEY = "sk-or-tu-clave-aqui"
```

Linux / macOS (bash):
```bash
export GPT_OSS_URL="http://DIRECCION_DE_TU_SERVIDOR:PUERTO/v1"
export GPT_OSS_MODEL="nombre-de-tu-modelo"
export OPENROUTER_API_KEY="sk-or-tu-clave-aqui"
```

**Opción B — Editar el código (no recomendado; nunca escriba claves en el código ni las suba a Git):**

Abre `src/sistema_ecu911.py`, busca la clase `ConfiguracionSistema` (cerca de la línea 116) y reemplaza los valores por defecto:

- `GPT_OSS_URL` → la dirección de tu servidor.
- `GPT_OSS_MODEL` → el nombre del modelo que sirve tu servidor.
- `OPENROUTER_API_KEY` → tu clave de OpenRouter (solo por variable de entorno).

### 4.2 Otros parámetros opcionales

En la misma clase `ConfiguracionSistema`:

| Parámetro | Valor por defecto | Qué controla |
|-----------|-------------------|--------------|
| `CLAUDE_MODEL` | `anthropic/claude-sonnet-4-6` | Modelo evaluador en OpenRouter |
| `MODELO_SPACY` | `es_core_news_md` | Modelo de análisis sintáctico |
| `MODELO_BERT` | `bert-base-multilingual-cased` | Modelo de similitud semántica |
| `BERT_FUSION_W_CLAUDE` | `0.65` | Peso de Claude en la fusión |
| `BERT_FUSION_W_BERT` | `0.35` | Peso de BERT en la fusión |

Los dos pesos de fusión deben sumar 1.0 o el programa aborta con un error de aserción.

Para mejor calidad en español puro, cambia `MODELO_BERT` a `dccuchile/bert-base-spanish-wwm-cased` (BETO).

---

## 5. Formato del CSV de entrada

`conv_seleccionadas.csv` tiene una fila por turno de conversación. Columnas obligatorias:

| Columna | Significado | Ejemplo |
|---------|-------------|---------|
| `codigo` | ID de la conversación (se trata como texto) | `1730` |
| `rol` | Quién habla: `O` operador, `A` alertante | `A` |
| `orden` | Posición del turno dentro de la conversación | `2` |
| `texto` | Lo que se dijo en ese turno | `buenas noches vivo en la ciudadela...` |
| `clave` | Urgencia: `verde`, `amarilla`, `naranja`, `roja` | `roja` |
| `tipo_incidente` | Categoría del incidente (ver lista abajo) | `Seguridad Ciudadana` |
| `info_caso` | Metadatos del caso (provincia, cantón, referencia) | `provincia=CA_AR\|canton=AZOGUES\|...` |

**Tipos de incidente reconocidos:** Seguridad Ciudadana, Gestion de Siniestros, Gestion de Riesgos, Gestion Sanitaria, Transito y Movilidad, Servicio Militar, Servicios Municipales.

El programa prueba varias codificaciones automáticamente (utf-8, utf-8-sig, latin-1, iso-8859-1), así que no necesitas convertir el archivo a mano.

Si quieres usar tu propio corpus, respeta estas columnas y reemplaza `conv_seleccionadas.csv` (o apunta a otro archivo con la variable de entorno `RUTA_CONVERSACIONES`).

---

## 6. Cómo ejecutar el programa

Con el entorno activado y la configuración lista, desde esta carpeta:

### Modo demo (rápido — 1 conversación al azar)

Recomendado para la primera prueba. Procesa una sola conversación elegida al azar y recorre todo el pipeline.

```bash
python src/sistema_ecu911.py --demo_uno
```

Para que la conversación elegida sea siempre la misma (reproducibilidad), fija una semilla:

```bash
python src/sistema_ecu911.py --demo_uno --sem 42
```

### Modo completo

Procesa todo el corpus para las estadísticas, pero **solo genera y evalúa preguntas para las conversaciones en las posiciones 100 a 149** (50 conversaciones). Este rango está fijo en el código (`convs[100:150]`); puedes cambiarlo si lo necesitas.

```bash
python src/sistema_ecu911.py
```

### Argumentos disponibles

| Argumento | Tipo | Por defecto | Descripción |
|-----------|------|-------------|-------------|
| `--demo_uno` | bandera | desactivado | Procesa 1 conversación aleatoria en vez del lote |
| `--sem` | entero | aleatorio | Semilla para reproducir la selección aleatoria |

---

## 7. Qué archivos genera

Al terminar, el programa escribe estos archivos en el directorio desde donde lo ejecutaste.

### Archivos JSON

| Archivo | Contenido |
|---------|-----------|
| `preguntas_generadas.json` | Resultado completo: metadata, configuración, y por cada conversación el detalle de preguntas, scores de los tres evaluadores y la pregunta recomendada |
| `estadisticas_corpus.json` | Estadísticas descriptivas del corpus (conteos, distribuciones, promedios) |

### Archivos CSV (7 archivos)

| Archivo | Una fila por... | Para qué sirve |
|---------|-----------------|----------------|
| `resumen_conversaciones.csv` | conversación | Vista general: KPI, tipos de ambigüedad, pregunta recomendada |
| `turnos_ambiguedad.csv` | turno ambiguo | Detalle léxico y sintáctico de cada señal de ambigüedad |
| `preguntas_genericas.csv` | pregunta genérica | **Sale vacío:** el bloque de preguntas genéricas está comentado en el código |
| `preguntas_contextuales.csv` | pregunta (orden GPT-OSS) | Preguntas en el orden original en que las generó el modelo |
| `preguntas_ordenadas_relevancia.csv` | pregunta (ranking Claude) | Ranking según el juez Claude con `score_claude` |
| `preguntas_ranking_bert.csv` | pregunta (ranking BERT) | Ranking según similitud semántica con `score_bert` |
| `preguntas_ranking_fusion.csv` | pregunta (ranking final) | **Ranking definitivo** con `score_final`, `score_claude`, `score_bert` y la marca `es_recomendada` |

El archivo clave es **`preguntas_ranking_fusion.csv`**: contiene el ranking final fusionado y permite comparar los tres evaluadores lado a lado.

---

## 8. El KPI de ambigüedad

El sistema mide cuánta ambigüedad hay en lo que dice el alertante con un indicador normalizado entre 0 y 1:

```
kpi_raw  = (señales de ambigüedad totales) / (palabras del alertante)
kpi_norm = log(1 + kpi_raw · 20) / log(1 + 20)
```

La escala logarítmica evita que conversaciones muy cortas con una o dos señales disparen el indicador. Según el valor, la conversación cae en un rango que define cuántas preguntas extra se generan:

| Rango KPI | Intervalo | Preguntas extra | Máx. contextuales | Interpretación |
|-----------|-----------|-----------------|-------------------|----------------|
| Sin ambigüedad | 0.00 – 0.10 | 0 | 2 | Conversación clara |
| Baja | 0.10 – 0.30 | 1 | 5 | Señales menores |
| Media | 0.30 – 0.55 | 2 | 8 | Se requiere clarificación |
| Alta | 0.55 – 0.80 | 3 | 11 | Priorizar preguntas clave |
| Crítica | 0.80 – 1.01 | 4 | 15 | Máxima intervención |

---

## 9. Problemas frecuentes y soluciones

### `ModuleNotFoundError: No module named 'transformers'` (o `'torch'`)

Faltan las dependencias de BERT. Con el entorno activado: `pip install transformers torch`.

### `No se pudo leer el archivo` o error de columnas faltantes

El CSV no está donde el programa lo busca, o le faltan columnas. Verifica que `conv_seleccionadas.csv` esté en esta carpeta y tenga las 7 columnas de la sección 5. Para usar otra ubicación, define la variable `RUTA_CONVERSACIONES`.

### `[ERROR modelo]` o el ranking sale vacío

El servidor GPT-OSS no responde. Revisa que la dirección de `GPT_OSS_URL` sea correcta, que el servidor esté encendido y accesible desde tu red, y que `GPT_OSS_MODEL` coincida con el nombre del modelo que sirve. Sin generación no hay preguntas que evaluar.

### `[ERROR Claude API]`

La llamada a OpenRouter falló: sin internet, API key inválida, o sin crédito. El programa sigue, pero aplica scores lineales como respaldo y el juicio de Claude pierde valor. Revisa tu `OPENROUTER_API_KEY`.

### La primera ejecución parece "colgada" al cargar BERT

No está colgada: está descargando el modelo (~400–700 MB) de Hugging Face. Espera a que termine. Las siguientes ejecuciones usan la caché y arrancan rápido.

### `preguntas_genericas.csv` sale vacío

Es el comportamiento actual esperado. El bloque que genera preguntas genéricas está comentado en el código (cerca de las líneas 1145–1160). Solo se generan preguntas contextuales. Si las necesitas, descoméntalo.

---

## 10. Resumen rápido (cheat sheet)

```bash
# 1. Instalar (una sola vez)
python -m venv venv
# Activar: Windows -> .\venv\Scripts\Activate.ps1   |   Linux/macOS -> source venv/bin/activate
pip install -r requirements.txt
python -m spacy download es_core_news_md

# 2. Configurar (una sola vez por terminal)
#    Windows:  $env:GPT_OSS_URL="..."; $env:OPENROUTER_API_KEY="..."
#    Linux:    export GPT_OSS_URL="..."; export OPENROUTER_API_KEY="..."

# 3. Ejecutar
python src/sistema_ecu911.py --demo_uno --sem 42   # prueba rápida
python src/sistema_ecu911.py                       # corrida completa

# 4. Revisar el resultado principal
#    -> preguntas_ranking_fusion.csv
```
