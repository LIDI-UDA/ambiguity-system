"""
SISTEMA DE GENERACIÓN DE PREGUNTAS ACLARATORIAS PARA ECU 911
Basado en Metodología CRISP-DM / SPEM 2.0
Autor: Alexander Siguenza
Fecha: 2025 — versión 3

Fases implementadas:
1. Comprensión de Datos
2. Preparación de Datos
3. Modelado (Módulo Generativo)
3b. Evaluación de Relevancia con Claude Sonnet (LLM-as-Judge)
3c. Evaluación Semántica con BERT (similitud coseno, naturaleza distinta)
3d. Fusión Ponderada de Evaluadores (Claude + BERT → ranking final)

Cambios v3 respecto a v2:
- EvaluadorBERT: evalúa cada pregunta midiendo similitud coseno entre el
  embedding mean-pooled de la pregunta y el del resumen de contexto anónimo,
  usando bert-base-multilingual-cased (o BETO si se configura).
  Naturaleza radicalmente distinta a Claude: encoder discriminativo vs.
  decoder generativo, sin instrucciones de rol ni razonamiento explícito.
- FusionEvaluadores: combina scores Claude (w=0.65) y BERT (w=0.35)
  alineando primero ambos vectores al orden original de GPT-OSS antes de
  calcular el score ponderado final.
- Nuevo CSV de salida: preguntas_ranking_fusion.csv con score_claude,
  score_bert y score_final por pregunta para análisis en tesis.
- preguntas_ordenadas_relevancia.csv ahora incluye también score_bert
  y score_final para comparación directa de los tres evaluadores.
- Dependencias adicionales: transformers, torch, scikit-learn.
"""

import argparse
import json
import math
import os
import random
import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import spacy
from openai import OpenAI
import requests

warnings.filterwarnings("ignore")

# Carpeta donde vive este script. Se usa para localizar el CSV de entrada
# sin depender de rutas absolutas de una máquina concreta (portabilidad).
_DIR_BASE = os.path.dirname(os.path.abspath(__file__))


# =============================================================================
# SECCIÓN 0 – KPI LOGARÍTMICO Y TABLA DE RANGOS
# =============================================================================

KPI_ESCALA: float = 20.0

RANGOS_KPI: List[Dict] = [
    {"nombre": "Sin ambigüedad",     "min": 0.00, "max": 0.10,
     "extra_gen": 0, "max_ctx":  2, "desc": "Conversación clara, sin señales relevantes"},
    {"nombre": "Baja ambigüedad",    "min": 0.10, "max": 0.30,
     "extra_gen": 1, "max_ctx":  5, "desc": "Señales menores, preguntas mínimas"},
    {"nombre": "Media ambigüedad",   "min": 0.30, "max": 0.55,
     "extra_gen": 2, "max_ctx":  8, "desc": "Señales moderadas, se requiere clarificación"},
    {"nombre": "Alta ambigüedad",    "min": 0.55, "max": 0.80,
     "extra_gen": 3, "max_ctx": 11, "desc": "Muchas señales, priorizar preguntas clave"},
    {"nombre": "Crítica ambigüedad", "min": 0.80, "max": 1.01,
     "extra_gen": 4, "max_ctx": 15, "desc": "Conversación muy confusa, máxima intervención"},
]


def calcular_kpi(amb_total: int, n_palabras_alertante: int,
                 escala: float = KPI_ESCALA) -> float:
    """
    kpi_raw  = amb_total / n_palabras_alertante
    kpi_norm = log(1 + kpi_raw * escala) / log(1 + escala)
    Retorna 0.0 si no hay palabras del alertante.
    """
    if n_palabras_alertante <= 0:
        return 0.0
    kpi_raw = amb_total / n_palabras_alertante
    kpi_norm = math.log1p(kpi_raw * escala) / math.log1p(escala)
    return round(min(kpi_norm, 1.0), 4)


def rango_kpi(kpi: float) -> Dict:
    for r in RANGOS_KPI:
        if r["min"] <= kpi < r["max"]:
            return r
    return RANGOS_KPI[-1]


def imprimir_tabla_rangos():
    sep = "=" * 80
    print(f"\n{sep}")
    print("  TABLA DE RANGOS KPI DE AMBIGÜEDAD  (escala logarítmica [0 – 1])")
    print(sep)
    print(
        f"  {'Rango':<22} {'KPI min':>8} {'KPI max':>8}"
        f" {'Extra gen':>10} {'Máx ctx':>8}  Descripción"
    )
    print("-" * 80)
    for r in RANGOS_KPI:
        print(
            f"  {r['nombre']:<22} {r['min']:>8.2f} {r['max']:>8.2f}"
            f" {r['extra_gen']:>10} {r['max_ctx']:>8}  {r['desc']}"
        )
    print(sep + "\n")


# =============================================================================
# SECCIÓN 1 – CONFIGURACIÓN GLOBAL
# =============================================================================

@dataclass
class ConfiguracionSistema:
    # API GPT-OSS
    # Cambia la URL por la de tu servidor GPT-OSS, o expórtala con la
    # variable de entorno GPT_OSS_URL antes de ejecutar el programa.
    GPT_OSS_URL: str   = os.environ.get("GPT_OSS_URL", "http://localhost:8000/v1")
    GPT_OSS_KEY: str   = os.environ.get("GPT_OSS_KEY", "EMPTY")
    GPT_OSS_MODEL: str = os.environ.get("GPT_OSS_MODEL", "GPT-oss-20b")

    # Rutas. Por defecto el CSV se busca junto a este script. Puedes apuntar
    # a otra ubicación con la variable de entorno RUTA_CONVERSACIONES.
    RUTA_CONVERSACIONES: str = os.environ.get(
        "RUTA_CONVERSACIONES",
        os.path.join(_DIR_BASE, "conv_seleccionadas.csv"),
    )
    RUTA_SALIDA_JSON:  str = "preguntas_generadas.json"
    RUTA_ESTADISTICAS: str = "estadisticas_corpus.json"

    # API Claude (via OpenRouter).
    # Define la API key SOLO mediante la variable de entorno OPENROUTER_API_KEY
    # (ver .env.example). Nunca la escribas en el código ni la subas a Git.
    OPENROUTER_API_KEY:   str = os.environ.get("OPENROUTER_API_KEY", "")
    OPENROUTER_URL:       str = "https://openrouter.ai/api/v1/chat/completions"
    CLAUDE_MODEL:         str = "anthropic/claude-sonnet-4-6"

    # Modelo spaCy
    MODELO_SPACY: str = "es_core_news_md"

    # ── NUEVO v3: modelo BERT ─────────────────────────────────────────────────
    # Opciones recomendadas:
    #   "bert-base-multilingual-cased"           → mBERT, cubre español, ~400 MB
    #   "dccuchile/bert-base-spanish-wwm-cased"  → BETO, español puro, mejor calidad
    MODELO_BERT: str = "bert-base-multilingual-cased"

    # Pesos de fusión (deben sumar 1.0)
    BERT_FUSION_W_CLAUDE: float = 0.65
    BERT_FUSION_W_BERT:   float = 0.35

    # Inicializados en __post_init__
    TIPOS_INCIDENTE: List[str]      = None
    CLAVES_URGENCIA: List[str]      = None
    BASE_PREG_GEN:   Dict[str, int] = None
    MIN_PREG_CTX:    Dict[str, int] = None

    def __post_init__(self):
        self.TIPOS_INCIDENTE = [
            "Seguridad Ciudadana",
            "Gestion de Siniestros",
            "Gestion de Riesgos",
            "Gestion Sanitaria",
            "Transito y Movilidad",
            "Servicio Militar",
            "Servicios Municipales",
        ]
        self.CLAVES_URGENCIA = ["verde", "amarilla", "naranja", "roja"]
        self.BASE_PREG_GEN = {
            "verde":    1,
            "amarilla": 2,
            "naranja":  3,
            "roja":     4,
        }
        self.MIN_PREG_CTX = {
            "verde":    1,
            "amarilla": 2,
            "naranja":  3,
            "roja":     4,
        }


config = ConfiguracionSistema()


# =============================================================================
# SECCIÓN 2 – PATRONES LÉXICOS DE AMBIGÜEDAD
# =============================================================================

_P_DEIXIS = [
    r"\baqui\b", r"\bah[ií]\b", r"\ball[aá]\b", r"\bac[aá]\b",
    r"\bpor\s+aqui\b", r"\bpor\s+alla\b", r"\beste\s+lugar\b",
    r"\bmi\s+casa\b", r"\bmi\s+domicilio\b", r"\bpor\s+mi\s+casa\b",
]
_P_VAGUEDAD = [
    r"\balgo\b", r"\balguien\b", r"\bunos?\b", r"\balgunas?\b", r"\bvarios?\b",
    r"\bcierto\b", r"\bciertos?\b", r"\bcomo\s+que\b", r"\bmedio\b",
    r"\bmas\s+o\s+menos\b", r"\bno\s+se\b", r"\bno\s+sé\b",
]
_P_INCERTIDUMBRE = [
    r"\bcreo\b", r"\bpienso\b", r"\bme\s+parece\b", r"\bparece\b",
    r"\btal\s+vez\b", r"\bquiz[aá]\b", r"\bposiblemente\b",
    r"\bprobablemente\b", r"\bdebe\s+ser\b",
]
_P_TIEMPO = [
    r"\bahorita\b", r"\breci[eé]n\b", r"\bhace\s+rato\b", r"\bhace\s+un\s+rato\b",
    r"\bya\b", r"\ben\s+un\s+momento\b", r"\bdesde\s+hace\b", r"\bhace\s+poco\b",
]
_P_UBI = [
    r"\bno\s+se\s+la\s+direcci[oó]n\b", r"\bno\s+recuerdo\s+la\s+direcci[oó]n\b",
    r"\bno\s+se\s+la\s+ubicaci[oó]n\b", r"\bno\s+se\s+d[oó]nde\b",
    r"\bpor\s+aqu[ií]\b", r"\bpor\s+all[aá]\b",
]

PATRONES_LEXICOS: Dict[str, List[str]] = {
    "deixis":         _P_DEIXIS,
    "vaguedad":       _P_VAGUEDAD,
    "incertidumbre":  _P_INCERTIDUMBRE,
    "tiempo_vago":    _P_TIEMPO,
    "ubi_incompleta": _P_UBI,
}

ETIQUETAS_TIPO_AMB: Dict[str, str] = {
    "deixis":               "Referencia deíctica (aquí, allá, mi casa…)",
    "vaguedad":             "Expresión vaga (algo, alguien, más o menos…)",
    "incertidumbre":        "Incertidumbre epistémica (creo, parece, quizá…)",
    "tiempo_vago":          "Referencia temporal imprecisa (ahorita, hace rato…)",
    "ubi_incompleta":       "Ubicación incompleta o desconocida",
    "sin_sujeto":           "Oración sin sujeto explícito",
    "preposicion_ambigua":  "Preposición con múltiples interpretaciones",
    "modificador_temporal": "Modificador temporal ambiguo",
    "pronombre_ambiguo":    "Pronombre sin referente claro",
    "coordinacion_ambigua": "Coordinación sintáctica ambigua",
}


def _detectar_lexicos(txt_norm: str) -> Dict[str, int]:
    return {
        cat: sum(1 for p in pats if re.search(p, txt_norm))
        for cat, pats in PATRONES_LEXICOS.items()
    }


def _normalizar(s: str) -> str:
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r"\d+", " ", s)
    s = re.sub(r"[^\wáéíóúüñ\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# =============================================================================
# FASE 1: COMPRENSIÓN DE DATOS
# =============================================================================

class CompresionDatos:
    """Carga y análisis descriptivo del corpus."""

    def __init__(self, ruta_archivo: str):
        self.ruta_archivo = ruta_archivo
        self.df: Optional[pd.DataFrame] = None
        self.estadisticas: Dict = {}

    def cargar_datos(self) -> pd.DataFrame:
        print("=" * 70)
        print("FASE 1: COMPRENSIÓN DE DATOS")
        print("=" * 70)

        for enc in ["utf-8", "utf-8-sig", "latin-1", "iso-8859-1"]:
            try:
                self.df = pd.read_csv(
                    self.ruta_archivo, sep=",", encoding=enc,
                    dtype={"codigo": str},
                )
                print(f"Archivo cargado con codificación: {enc}")
                break
            except UnicodeDecodeError:
                continue

        if self.df is None:
            raise ValueError("No se pudo leer el archivo con ninguna codificación.")

        cols_req = ["codigo", "rol", "orden", "texto", "clave",
                    "tipo_incidente", "info_caso"]
        falt = set(cols_req) - set(self.df.columns)
        if falt:
            raise ValueError(f"Columnas faltantes: {falt}")

        print(f"Columnas validadas   : {list(self.df.columns)}")
        print(f"Total turnos         : {len(self.df)}")
        print(f"Conversaciones únicas: {self.df['codigo'].nunique()}")
        return self.df

    def analizar_corpus(self) -> Dict:
        print("\n" + "-" * 70)
        print("ANÁLISIS DEL CORPUS")
        print("-" * 70)

        if self.df is None:
            raise ValueError("Primero cargue los datos.")

        total_conv   = self.df["codigo"].nunique()
        total_turnos = len(self.df)

        self.estadisticas = {
            "total_conversaciones":      int(total_conv),
            "total_turnos":              int(total_turnos),
            "turnos_operador":           int((self.df["rol"] == "O").sum()),
            "turnos_alertante":          int((self.df["rol"] == "A").sum()),
            "promedio_turnos_por_conv":  float(total_turnos / total_conv) if total_conv else 0.0,
            "distribucion_tipos":        self.df["tipo_incidente"].value_counts().to_dict(),
            "distribucion_claves":       self.df["clave"].value_counts().to_dict(),
            "longitud_promedio_mensaje": float(self.df["texto"].astype(str).str.len().mean()),
            "palabras_promedio_mensaje": float(
                self.df["texto"].astype(str).str.split().str.len().mean()
            ),
        }

        print(f"Conversaciones     : {self.estadisticas['total_conversaciones']}")
        print(f"Turnos totales     : {self.estadisticas['total_turnos']}")
        print(f"  Operador         : {self.estadisticas['turnos_operador']}")
        print(f"  Alertante        : {self.estadisticas['turnos_alertante']}")
        print(f"Turnos/conv (prom) : {self.estadisticas['promedio_turnos_por_conv']:.2f}")

        print("\nDistribución por tipo de incidente:")
        for t, c in self.estadisticas["distribucion_tipos"].items():
            print(f"  {t}: {c} ({c / total_turnos * 100:.1f}%)")

        print("\nDistribución por clave de urgencia:")
        for cl, c in self.estadisticas["distribucion_claves"].items():
            print(f"  {cl}: {c} ({c / total_turnos * 100:.1f}%)")

        print(f"\nLong. promedio (chars): {self.estadisticas['longitud_promedio_mensaje']:.1f}")
        print(f"Palabras prom./mensaje: {self.estadisticas['palabras_promedio_mensaje']:.1f}")
        return self.estadisticas

    def guardar_estadisticas(self, ruta: str):
        if not self.estadisticas:
            return
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(self.estadisticas, f, ensure_ascii=False, indent=2)
        print(f"\nEstadísticas guardadas en: {ruta}")


# =============================================================================
# FASE 2: PREPARACIÓN DE DATOS
# =============================================================================

class PreparacionDatos:
    """Limpieza, análisis sintáctico y detección de ambigüedad (léxica + sintáctica)."""

    def __init__(self):
        print("\n" + "=" * 70)
        print("FASE 2: PREPARACIÓN DE DATOS")
        print("=" * 70)

        try:
            self.nlp = spacy.load(config.MODELO_SPACY)
            print(f"Modelo spaCy cargado: {config.MODELO_SPACY}")
        except OSError:
            print(f"Modelo {config.MODELO_SPACY} no encontrado. Instalando…")
            import os
            os.system(f"python -m spacy download {config.MODELO_SPACY}")
            self.nlp = spacy.load(config.MODELO_SPACY)

        self.reglas_sint = {
            "preposiciones_ambiguas":  ["con", "en", "de", "por", "para"],
            "modificadores_ambiguos":  ["antes", "despues", "mientras", "cuando"],
            "pronombres_ambiguos":     ["el", "ella", "eso", "esto", "esa", "ese"],
            "coordenadas_ambiguas":    ["y", "o"],
        }

    def _detectar_sintactica(self, doc) -> Tuple[List[str], List[str]]:
        tipos, detalles = [], []

        if not any(t.dep_ == "nsubj" for t in doc) and len(doc) > 3:
            tipos.append("sin_sujeto")
            detalles.append("Oración sin sujeto explícito")

        for t in doc:
            if (t.pos_ == "ADP"
                    and t.text in self.reglas_sint["preposiciones_ambiguas"]
                    and len(list(t.children)) > 1):
                tipos.append("preposicion_ambigua")
                detalles.append(f"Preposición '{t.text}' con múltiples interpretaciones")

        for t in doc:
            if t.text in self.reglas_sint["modificadores_ambiguos"]:
                tipos.append("modificador_temporal")
                detalles.append(f"Modificador temporal '{t.text}' ambiguo")

        for t in doc:
            if t.pos_ == "PRON" and t.text in self.reglas_sint["pronombres_ambiguos"]:
                tipos.append("pronombre_ambiguo")
                detalles.append(f"Pronombre '{t.text}' sin referente claro")

        for t in doc:
            if (t.dep_ == "cc"
                    and t.text in self.reglas_sint["coordenadas_ambiguas"]
                    and t.head.pos_ in ["NOUN", "VERB"]):
                tipos.append("coordinacion_ambigua")
                detalles.append(f"Coordinación con '{t.text}' ambigua")

        return tipos, detalles

    def detectar_ambiguedad(self, doc, txt_norm: str) -> Dict:
        sint_tipos, sint_det = self._detectar_sintactica(doc)
        lex_conteos = _detectar_lexicos(txt_norm)

        lex_tipos = [c for c, n in lex_conteos.items() if n > 0]
        lex_det   = [
            f"{ETIQUETAS_TIPO_AMB.get(c, c)}: {n} señal(es)"
            for c, n in lex_conteos.items() if n > 0
        ]

        todos_tipos    = list(dict.fromkeys(sint_tipos + lex_tipos))
        todos_detalles = sint_det + lex_det

        return {
            "es_ambiguo":      len(todos_tipos) > 0,
            "tipos":           todos_tipos,
            "detalles":        todos_detalles,
            "conteos_lexicos": lex_conteos,
            "amb_score":       len(sint_tipos) + sum(lex_conteos.values()),
        }

    def procesar_conversacion(self, df_conv: pd.DataFrame) -> Dict:
        turnos: List[Dict] = []

        for _, row in df_conv.iterrows():
            txt_orig = str(row["texto"]) if not pd.isna(row["texto"]) else ""
            txt_norm = _normalizar(txt_orig)
            doc      = self.nlp(txt_norm)
            amb      = self.detectar_ambiguedad(doc, txt_norm)
            n_tok    = len(txt_orig.split())

            turnos.append({
                "rol":            str(row["rol"]),
                "orden":          int(row["orden"]),
                "texto_original": txt_orig,
                "texto_limpio":   txt_norm,
                "n_tokens":       n_tok,
                "ambiguedad":     amb,
                "tokens":         [t.text   for t in doc],
                "lemas":          [t.lemma_ for t in doc],
                "pos_tags":       [t.pos_   for t in doc],
                "dependencias":   [(t.text, t.dep_, t.head.text) for t in doc],
            })

        num_amb         = sum(1 for t in turnos if t["ambiguedad"]["es_ambiguo"])
        amb_total       = sum(t["ambiguedad"]["amb_score"] for t in turnos)
        n_pal_alertante = sum(t["n_tokens"] for t in turnos if t["rol"] == "A")

        kpi = calcular_kpi(amb_total, n_pal_alertante)
        rng = rango_kpi(kpi)

        tipos_conv: Dict[str, int] = {}
        for t in turnos:
            for tp in t["ambiguedad"]["tipos"]:
                tipos_conv[tp] = tipos_conv.get(tp, 0) + 1

        return {
            "codigo":               str(df_conv["codigo"].iloc[0]),
            "tipo_incidente":       str(df_conv["tipo_incidente"].iloc[0]),
            "clave":                str(df_conv["clave"].iloc[0]).lower(),
            "turnos":               turnos,
            "num_turnos_ambiguos":  int(num_amb),
            "amb_total":            int(amb_total),
            "n_palabras_alertante": int(n_pal_alertante),
            "kpi":                  kpi,
            "rango_kpi":            rng["nombre"],
            "tipos_ambiguedad_conv": tipos_conv,
        }

    def procesar_corpus_completo(self, df: pd.DataFrame) -> List[Dict]:
        print("\n" + "-" * 70)
        print("PROCESAMIENTO DEL CORPUS")
        print("-" * 70)

        convs: List[Dict] = []
        cods = df["codigo"].unique().tolist()

        for i, cod in enumerate(cods, 1):
            print(f"Procesando conversación {i}/{len(cods)} (código: {cod})", end="\r")
            dfc = df[df["codigo"] == cod].sort_values("orden")
            convs.append(self.procesar_conversacion(dfc))

        print(f"\n{len(convs)} conversaciones procesadas")

        total_t = sum(len(c["turnos"]) for c in convs)
        amb_t   = sum(c["num_turnos_ambiguos"] for c in convs)
        kpi_m   = float(np.mean([c["kpi"] for c in convs])) if convs else 0.0

        if total_t:
            print(f"Turnos ambiguos   : {amb_t}/{total_t} ({amb_t / total_t * 100:.1f}%)")
        print(f"KPI medio corpus  : {kpi_m:.4f}  →  {rango_kpi(kpi_m)['nombre']}")
        return convs


# =============================================================================
# FASE 3: MODELADO (GPT-OSS)
# =============================================================================

class ModuloGenerativo:
    """Generación de preguntas aclaratorias con GPT-OSS, controlada por KPI."""

    def __init__(self):
        print("\n" + "=" * 70)
        print("FASE 3: MODELADO – MÓDULO GENERATIVO")
        print("=" * 70)

        self.client = OpenAI(base_url=config.GPT_OSS_URL, api_key=config.GPT_OSS_KEY)
        print(f"GPT-OSS  URL  : {config.GPT_OSS_URL}")
        print(f"Modelo        : {config.GPT_OSS_MODEL}")

    def calc_n_genericas(self, clave: str, kpi: float) -> Tuple[int, Dict]:
        base  = config.BASE_PREG_GEN.get(clave, 5)
        rng   = rango_kpi(kpi)
        extra = rng["extra_gen"]
        n     = base + extra
        return n, {"base": base, "extra_kpi": extra, "rango": rng["nombre"], "kpi": kpi}

    def calc_n_contextuales(self, clave: str, kpi: float,
                             num_amb: int) -> Tuple[int, Dict]:
        if num_amb <= 0 or kpi <= 0:
            return 0, {"motivo": "sin_ambiguedad", "kpi": kpi}

        minimo    = config.MIN_PREG_CTX.get(clave, 2)
        rng       = rango_kpi(kpi)
        maximo    = rng["max_ctx"]
        rng_span  = rng["max"] - rng["min"]
        kpi_local = (kpi - rng["min"]) / rng_span if rng_span > 0 else 1.0
        n = int(round(minimo + kpi_local * (maximo - minimo)))
        n = max(minimo, min(n, maximo))

        return n, {
            "minimo": minimo, "maximo": maximo,
            "kpi_local": round(kpi_local, 3),
            "rango": rng["nombre"], "kpi": kpi,
        }

    def _prompt_sistema(self, tipo: str, clave: str, n_preg: int) -> str:
        urg = {
            "verde":    "baja urgencia",
            "amarilla": "urgencia moderada",
            "naranja":  "urgencia media",
            "roja":     "urgencia alta – crítica",
        }
        ctx = {
            "Seguridad Ciudadana": (
                "Prioriza: ubicación exacta, número de personas involucradas, "
                "presencia de armas, estado de víctimas."
            ),
            "Gestion de Siniestros": (
                "Prioriza: tipo de siniestro, extensión del daño, personas "
                "atrapadas, riesgos adicionales."
            ),
            "Gestion Sanitaria": (
                "Prioriza: síntomas, estado de consciencia, edad del paciente, "
                "condiciones preexistentes."
            ),
            "Transito y Movilidad": (
                "Prioriza: número de vehículos, personas heridas, bloqueo de "
                "vías, daños materiales."
            ),
            "Gestion de Riesgos": (
                "Prioriza: tipo de riesgo, magnitud, zonas afectadas, "
                "población en peligro inmediato."
            ),
            "Servicios Municipales": (
                "Prioriza: servicio requerido, ubicación exacta, afectación "
                "a vía pública o servicios básicos."
            ),
            "Servicio Militar": (
                "Prioriza: tipo de apoyo requerido, nivel de seguridad, "
                "coordinación interinstitucional, riesgos presentes."
            ),
        }

        return (
            f"Eres un asistente experto del despacho de llamadas de emergencia "
            f"de la Policía Nacional del Ecuador especializado en {tipo}.\n\n"
            f"Situación: {urg.get(clave, 'urgencia desconocida')}.\n\n"
            f"Contexto de la emergencia: {ctx.get(tipo, 'Obtén información relevante.')}\n\n"
            "INSTRUCCIONES:\n"
            "1. Primero escribe un RESUMEN ANONIMO del contexto de la emergencia "
            "en 2-3 oraciones. Sin nombres, direcciones, telefonos ni cedulas. "
            "Bajo la etiqueta RESUMEN_CONTEXTO: <tu resumen>\n"
            f"2. Luego genera exactamente {n_preg} preguntas aclaratorias.\n"
            "3. Cada pregunta clara, directa y en espanol formal.\n"
            f"4. Escribe las {n_preg} preguntas numeradas, una por linea.\n"
        )

    def _parse_preguntas(self, txt: str, max_n: int) -> List[str]:
        preg = []
        for lin in txt.split("\n"):
            lin = lin.strip()
            if re.match(r"^\d+[\.)\]]\s*", lin):
                q = re.sub(r"^\d+[\.)\]]\s*", "", lin).strip()
                if q:
                    preg.append(q)
        return preg[:max_n]

    def _extraer_resumen(self, txt: str) -> str:
        match = re.search(r"RESUMEN_CONTEXTO:\s*(.+?)(?=\n\d+[\.)\]]|$)", txt, re.DOTALL)
        if match:
            return match.group(1).strip()
        for lin in txt.split("\n"):
            lin = lin.strip()
            if lin and not re.match(r"^\d+[\.)\]]", lin) and len(lin) > 20:
                return lin
        return ""

    def _llamar_modelo(self, sys_p: str, usr: str, max_tokens: int = 1400) -> str:
        try:
            r = self.client.chat.completions.create(
                model=config.GPT_OSS_MODEL,
                messages=[
                    {"role": "system", "content": sys_p},
                    {"role": "user",   "content": usr},
                ],
                temperature=0.7,
                max_tokens=max_tokens,
            )
            return r.choices[0].message.content or ""
        except Exception as e:
            print(f"\n  [ERROR modelo] {e}")
            return ""

    def generar_preguntas_genericas(
        self, tipo: str, clave: str, kpi: float = 0.0
    ) -> Tuple[List[str], Dict]:
        n_preg, info = self.calc_n_genericas(clave, kpi)
        usr = (
            f'Genera {n_preg} preguntas aclaratorias genéricas para emergencias '
            f'de tipo "{tipo}" con clave {clave}.\n\n'
            "Las preguntas deben ayudar al operador a obtener información crítica "
            "frecuentemente ausente en el reporte inicial."
        )
        resp = self._llamar_modelo(self._prompt_sistema(tipo, clave, n_preg), usr, 1200)
        return self._parse_preguntas(resp, n_preg), info

    def generar_preguntas_contextuales(
        self, conv: Dict
    ) -> Tuple[List[str], Dict, str]:
        kpi     = conv.get("kpi", 0.0)
        clave   = str(conv.get("clave", "verde")).lower()
        num_amb = int(conv.get("num_turnos_ambiguos", 0))

        n_preg, info = self.calc_n_contextuales(clave, kpi, num_amb)
        if n_preg <= 0:
            return [], info, ""

        turnos_amb_a = [
            t for t in conv["turnos"]
            if t["rol"] == "A" and t["ambiguedad"]["es_ambiguo"]
        ]
        if not turnos_amb_a:
            turnos_amb_a = [t for t in conv["turnos"] if t["rol"] == "A"][-2:]
        if not turnos_amb_a:
            return [], {**info, "motivo": "sin_turnos_alertante"}, ""

        fragmentos = []
        for t in turnos_amb_a[:4]:
            tipos_str = ", ".join(
                ETIQUETAS_TIPO_AMB.get(tp, tp) for tp in t["ambiguedad"]["tipos"]
            ) or "sin clasificar"
            fragmentos.append(
                f'[Alertante] "{t["texto_original"]}"\n'
                f'  → Tipos de ambigüedad: {tipos_str}'
            )
        contexto = "\n".join(fragmentos)

        tipos_conv = conv.get("tipos_ambiguedad_conv", {})
        tipos_desc = ", ".join(
            f"{ETIQUETAS_TIPO_AMB.get(k, k)} ({v} ocurrencia{'s' if v > 1 else ''})"
            for k, v in sorted(tipos_conv.items(), key=lambda x: -x[1]) if v > 0
        ) or "no identificados"

        sys_p = self._prompt_sistema(conv["tipo_incidente"], clave, n_preg)
        usr = (
            f"Conversación de emergencia — Código: {conv['codigo']}\n"
            f"Tipo de incidente: {conv['tipo_incidente']} | Clave: {clave.upper()}\n\n"
            f"KPI de ambigüedad: {kpi:.4f}  ({conv.get('rango_kpi', '?')})\n"
            f"Tipos presentes en la conversación: {tipos_desc}\n\n"
            "─── Turnos del alertante con ambigüedades detectadas ───\n"
            f"{contexto}\n\n"
            f"Genera {n_preg} preguntas aclaratorias ESPECÍFICAS que resuelvan "
            "cada tipo de ambigüedad detectada en los fragmentos anteriores. "
            "Prioriza las ambigüedades más frecuentes."
        )

        resp      = self._llamar_modelo(sys_p, usr, 1500)
        preguntas = self._parse_preguntas(resp, n_preg)
        resumen   = self._extraer_resumen(resp)
        return preguntas, info, resumen


# =============================================================================
# FASE 3b: EVALUACIÓN DE RELEVANCIA CON CLAUDE (OpenRouter) — LLM-as-Judge
# =============================================================================

class EvaluadorClaude:
    """
    Evalúa y reordena las preguntas generadas por GPT-OSS usando Claude Sonnet
    como juez razonado con tres criterios ponderados:
      A (40 %) — Pertinencia al tipo de emergencia y urgencia
      B (35 %) — Reducción de ambigüedad crítica
      C (25 %) — Impacto operativo inmediato
      Score = (0.40·A + 0.35·B + 0.25·C) / 10
    """

    def __init__(self):
        self.api_url = config.OPENROUTER_URL
        self.api_key = config.OPENROUTER_API_KEY
        if not self.api_key:
            print("  [AVISO] OPENROUTER_API_KEY no definida: el juez Claude fallará y se aplicarán "
                  "puntajes lineales de respaldo (los resultados NO serán comparables con el artículo).")
        self.model   = config.CLAUDE_MODEL
        print(f"EvaluadorClaude listo. Modelo: {self.model}")

    def _llamar_claude(self, prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "max_tokens": 1000,
            "messages": [{"role": "user", "content": prompt}],
        }
        try:
            r = requests.post(self.api_url, headers=headers, json=payload, timeout=60)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""
        except Exception as e:
            print(f"  [ERROR Claude API] {e}")
            return ""

    def evaluar_y_reordenar(
        self,
        resumen_contexto: str,
        preguntas: List[str],
        tipo_incidente: str,
        clave: str,
    ) -> Tuple[List[str], List[float], str]:
        """
        Retorna (preguntas_reordenadas, scores_claude, justificacion).
        Si la llamada falla aplica fallback lineal decreciente.
        """
        if not preguntas:
            return preguntas, [], ""

        lista_preg = "\n".join(f"{i+1}. {p}" for i, p in enumerate(preguntas))
        n = len(preguntas)

        prompt = (
            f"Eres un experto en protocolos de despacho de emergencias del ECU 911 Ecuador.\n\n"
            f"Contexto anónimo de la emergencia "
            f"(tipo: {tipo_incidente}, urgencia: {clave}):\n{resumen_contexto}\n\n"
            f"PREGUNTAS GENERADAS ({n} en total):\n{lista_preg}\n\n"
            "TAREA: Evalúa cada pregunta con tres criterios (0–10 cada uno):\n"
            "  A = Pertinencia al tipo de emergencia y urgencia\n"
            "  B = Capacidad de reducir la ambigüedad más crítica\n"
            "  C = Impacto operativo inmediato (cambia o acelera decisión del operador)\n\n"
            "Luego calcula el score compuesto: score = (0.40*A + 0.35*B + 0.25*C) / 10\n\n"
            "FORMATO DE RESPUESTA (obligatorio, sin texto adicional):\n"
            "SCORES:\n"
            "<número>. A=<0-10> B=<0-10> C=<0-10> SCORE=<0.00-1.00> | <texto pregunta>\n"
            "(una línea por pregunta, en orden de mayor a menor SCORE)\n\n"
            "JUSTIFICACION:\n"
            "<una sola oración explicando el criterio principal de ordenamiento>"
        )

        resp = self._llamar_claude(prompt)
        if not resp:
            scores_fb = [round(1 - i / n, 4) for i in range(n)]
            return preguntas, scores_fb, "Error al contactar Claude API. Scores lineales aplicados."

        preg_ordenadas: List[str]   = []
        scores:         List[float] = []
        justificacion:  str         = ""
        seccion_scores = False
        seccion_just   = False

        for lin in resp.split("\n"):
            lin = lin.strip()
            if lin.startswith("SCORES"):
                seccion_scores = True; seccion_just = False; continue
            if lin.startswith("JUSTIFICACION"):
                seccion_just = True; seccion_scores = False; continue

            if seccion_scores and re.match(r"^\d+[\.)\]]?\s*A=", lin):
                ma = re.search(r"A=(\d+(?:\.\d+)?)", lin)
                mb = re.search(r"B=(\d+(?:\.\d+)?)", lin)
                mc = re.search(r"C=(\d+(?:\.\d+)?)", lin)
                ms = re.search(r"SCORE=(\d+(?:\.\d+)?)", lin)
                mt = re.search(r"\|\s*(.+)$", lin)

                if mt:
                    preg_ordenadas.append(mt.group(1).strip())
                else:
                    txt = re.sub(r"^\d+[\.)\]]?\s*A=.*?SCORE=[\d.]+\s*", "", lin).strip()
                    if txt:
                        preg_ordenadas.append(txt)

                if ms:
                    sc = round(min(max(float(ms.group(1)), 0.0), 1.0), 4)
                elif ma and mb and mc:
                    A = float(ma.group(1)); B = float(mb.group(1)); C = float(mc.group(1))
                    sc = round(min((0.40*A + 0.35*B + 0.25*C) / 10, 1.0), 4)
                else:
                    sc = 0.0
                scores.append(sc)

            if seccion_just and lin:
                justificacion = lin
                seccion_just  = False

        if len(preg_ordenadas) < len(preguntas) or len(scores) < len(preguntas):
            print("  [AVISO] Parseo incompleto de Claude. Usando orden original + scores lineales.")
            scores_fb = [round(1 - i / n, 4) for i in range(n)]
            return preguntas, scores_fb, justificacion or "Parseo incompleto, orden original mantenido."

        return preg_ordenadas, scores, justificacion


# =============================================================================
# FASE 3c: EVALUACIÓN SEMÁNTICA CON BERT
# =============================================================================

class EvaluadorBERT:
    """
    Evalúa la relevancia de cada pregunta aclaratoria calculando la similitud
    coseno entre su embedding y el embedding del resumen de contexto anónimo,
    usando un modelo BERT encoder.

    NATURALEZA Y COMPLEMENTARIEDAD CON CLAUDE
    ──────────────────────────────────────────
    Claude razona con criterios explícitos de dominio (pertinencia, reducción
    de ambigüedad, impacto operativo). BERT, en cambio, opera como un
    codificador discriminativo: sin instrucciones de rol ni razonamiento
    explícito, produce representaciones vectoriales densas del texto y mide
    la proximidad semántica entre pregunta y contexto en ese espacio.

    Son evaluadores de naturaleza radicalmente distinta:
      Claude  → generativo, instruccionado, razonamiento explícito
      BERT    → discriminativo, no instruccionado, similitud vectorial pura

    Esta diferencia de naturaleza es precisamente lo que justifica la fusión:
    una pregunta que Claude considera pertinente Y que BERT coloca semánti-
    camente cerca del contexto tiene mayor probabilidad de ser relevante según
    el panel de expertos (correlación ρ de Spearman más alta).

    ESTRATEGIA DE EMBEDDING: mean-pooling
    ──────────────────────────────────────
    Se promedia sobre todos los tokens de la última capa oculta ponderando
    por la attention mask (excluye padding). Esto produce representaciones
    más estables para similitud de frases que el token [CLS] solo, que está
    optimizado para clasificación de secuencia, no para similitud de pares
    (Reimers & Gurevych, 2019 — Sentence-BERT).

    NORMALIZACIÓN DE SCORES
    ──────────────────────────────────────
    Los valores coseno en texto positivo oscilan en [0.5, 0.99]. Se aplica
    normalización min-max sobre el vector de scores del lote para mapear
    al rango [0, 1] antes de la fusión:
        score_norm_i = (sc_i - min_sc) / (max_sc - min_sc + ε)
    Si todas las preguntas tienen el mismo score (caso degenerado con una
    sola pregunta o contexto vacío), se devuelve 0.5 para todas.

    DEPENDENCIAS REQUERIDAS
    ──────────────────────────────────────
    pip install transformers torch scikit-learn
    """

    def __init__(self, nombre_modelo: str = None):
        try:
            from transformers import AutoTokenizer, AutoModel # type: ignore
            import torch # type: ignore
            from sklearn.metrics.pairwise import cosine_similarity as _cos
        except ImportError as e:
            raise ImportError(
                "Faltan dependencias de BERT. Instala con:\n"
                "  pip install transformers torch scikit-learn"
            ) from e

        self._cos_sim = _cos
        self._torch   = torch

        modelo = nombre_modelo or config.MODELO_BERT

        print(f"\n{'=' * 70}")
        print("  FASE 3c: EVALUADOR BERT (similitud semántica)")
        print(f"{'=' * 70}")
        print(f"  Modelo : {modelo}")
        print("  Cargando pesos… (primera ejecución descarga ~400 MB)")

        self.tokenizer = AutoTokenizer.from_pretrained(modelo)
        self.modelo    = AutoModel.from_pretrained(modelo)
        self.modelo.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.modelo.to(self.device)

        print(f"  Dispositivo: {self.device}")
        print(f"{'=' * 70}")

    # ── Embedding mean-pooled de un texto ────────────────────────────────────
    def _embed(self, texto: str) -> "np.ndarray":
        """
        Devuelve vector numpy de forma (1, hidden_size) con el embedding
        mean-pooled de la última capa oculta de BERT para el texto dado.
        Se trunca a 512 tokens (límite de BERT).
        """
        torch = self._torch

        inputs = self.tokenizer(
            texto,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.modelo(**inputs)

        # last_hidden_state: (1, seq_len, hidden_size)
        token_emb = outputs.last_hidden_state                          # (1, L, H)
        mask      = inputs["attention_mask"].unsqueeze(-1).float()     # (1, L, 1)
        mean_vec  = (token_emb * mask).sum(dim=1) / mask.sum(dim=1)   # (1, H)

        return mean_vec.squeeze(0).cpu().numpy().reshape(1, -1)

    # ── Evaluar un conjunto de preguntas ─────────────────────────────────────
    def evaluar(
        self,
        resumen_contexto: str,
        preguntas: List[str],
    ) -> Tuple[List[str], List[float]]:
        """
        Calcula score_bert_i = coseno(embed(pregunta_i), embed(resumen_contexto))
        para cada pregunta, normaliza con min-max al rango [0, 1] y devuelve:
            preguntas_ordenadas : de mayor a menor score_bert
            scores_bert         : scores normalizados, mismo orden
        """
        if not preguntas or not resumen_contexto.strip():
            n = len(preguntas)
            scores_fb = [round(1 - i / max(n, 1), 4) for i in range(n)]
            return preguntas, scores_fb

        emb_ctx    = self._embed(resumen_contexto)
        scores_raw = []

        for p in preguntas:
            emb_p = self._embed(p)
            sc    = float(self._cos_sim(emb_ctx, emb_p)[0][0])
            scores_raw.append(sc)

        arr   = np.array(scores_raw)
        rango = arr.max() - arr.min()

        if rango < 1e-6:
            scores_norm = [0.5] * len(preguntas)
        else:
            scores_norm = list(((arr - arr.min()) / rango).round(4))

        pares = sorted(zip(scores_norm, preguntas), key=lambda x: x[0], reverse=True)
        return [p for _, p in pares], [round(s, 4) for s, _ in pares]


# =============================================================================
# FASE 3d: FUSIÓN PONDERADA DE EVALUADORES (Claude + BERT)
# =============================================================================

class FusionEvaluadores:
    """
    Combina los scores de Claude y BERT en un score final mediante suma ponderada:

        S_final_i = W_CLAUDE · S_claude_i  +  W_BERT · S_bert_i

    JUSTIFICACIÓN DE PESOS (configurables en ConfiguracionSistema)
    ──────────────────────────────────────────────────────────────
    Claude (W=0.65) tiene mayor peso porque evalúa con criterios operativos
    explícitos y comprende el contexto situacional más allá de la similitud
    léxica. BERT (W=0.35) actúa como verificación ortogonal: es insensible
    al estilo del prompt y no puede ser "instruccionado" a dar cierto score.

    ALINEACIÓN AL ORDEN ORIGINAL
    ──────────────────────────────────────────────────────────────
    Claude y BERT devuelven las preguntas en órdenes distintos. Antes de
    calcular S_final se alinean ambos vectores de scores al orden original
    de GPT-OSS (el orden en que fueron generadas). Esto garantiza que el
    promedio ponderado combina scores de la MISMA pregunta.
    """

    def __init__(self):
        self.w_claude = config.BERT_FUSION_W_CLAUDE
        self.w_bert   = config.BERT_FUSION_W_BERT
        assert abs(self.w_claude + self.w_bert - 1.0) < 1e-6, \
            "BERT_FUSION_W_CLAUDE + BERT_FUSION_W_BERT debe ser 1.0"
        print(
            f"  FusionEvaluadores lista. "
            f"Pesos → Claude: {self.w_claude:.2f}  |  BERT: {self.w_bert:.2f}"
        )

    @staticmethod
    def _alinear(
        preguntas_orig:  List[str],
        preguntas_reord: List[str],
        scores_reord:    List[float],
    ) -> List[float]:
        """
        Devuelve un vector de scores alineado al orden de preguntas_orig.
        Si una pregunta no aparece en preguntas_reord se le asigna 0.0.
        La comparación se hace con texto normalizado (lower + strip) para
        tolerar diferencias mínimas de capitalización o espacios.
        """
        mapa = {p.strip().lower(): s for p, s in zip(preguntas_reord, scores_reord)}
        return [mapa.get(p.strip().lower(), 0.0) for p in preguntas_orig]

    def fusionar(
        self,
        preguntas_orig:   List[str],
        preguntas_claude: List[str],
        scores_claude:    List[float],
        preguntas_bert:   List[str],
        scores_bert:      List[float],
    ) -> Tuple[List[str], List[float], List[Dict]]:
        """
        Retorna:
            preguntas_final  : reordenadas por S_final descendente
            scores_final     : S_final [0, 1], mismo orden
            detalle          : lista de dicts con desglose completo por pregunta
        """
        n = len(preguntas_orig)
        if n == 0:
            return [], [], []

        sc_claude = self._alinear(preguntas_orig, preguntas_claude, scores_claude)
        sc_bert   = self._alinear(preguntas_orig, preguntas_bert,   scores_bert)

        sc_final = [
            round(self.w_claude * c + self.w_bert * b, 4)
            for c, b in zip(sc_claude, sc_bert)
        ]

        detalle = [
            {
                "pregunta":     preguntas_orig[i],
                "score_claude": round(sc_claude[i], 4),
                "score_bert":   round(sc_bert[i],   4),
                "score_final":  sc_final[i],
                "w_claude":     self.w_claude,
                "w_bert":       self.w_bert,
            }
            for i in range(n)
        ]

        detalle_ord  = sorted(detalle, key=lambda d: d["score_final"], reverse=True)
        preg_final   = [d["pregunta"]    for d in detalle_ord]
        scores_final = [d["score_final"] for d in detalle_ord]

        return preg_final, scores_final, detalle_ord


# =============================================================================
# ORQUESTADOR
# =============================================================================

class SistemaCompleto:
    def __init__(self):
        self.comprension      = CompresionDatos(config.RUTA_CONVERSACIONES)
        self.preparacion      = PreparacionDatos()
        self.generativo       = ModuloGenerativo()
        self.evaluador        = EvaluadorClaude()
        self.evaluador_bert   = EvaluadorBERT()          # ← NUEVO v3
        self.fusion           = FusionEvaluadores()      # ← NUEVO v3
        self.convs_procesadas: List[Dict] = []

        self.resultados = {
            "metadata": {
                "fecha_generacion": datetime.now().isoformat(),
                "kpi_escala":       KPI_ESCALA,
                "rangos_kpi":       RANGOS_KPI,
                "configuracion": {
                    "modelo_gpt":      config.GPT_OSS_MODEL,
                    "modelo_spacy":    config.MODELO_SPACY,
                    "modelo_bert":     config.MODELO_BERT,       # ← NUEVO v3
                    "fusion_w_claude": config.BERT_FUSION_W_CLAUDE,
                    "fusion_w_bert":   config.BERT_FUSION_W_BERT,
                    "claves_urgencia": config.CLAVES_URGENCIA,
                    "base_preg_gen":   config.BASE_PREG_GEN,
                    "min_preg_ctx":    config.MIN_PREG_CTX,
                },
            },
            "preguntas_genericas":   {},
            "ejemplos_contextuales": [],
        }

    def guardar_resultados(self):
        with open(config.RUTA_SALIDA_JSON, "w", encoding="utf-8") as f:
            json.dump(self.resultados, f, ensure_ascii=False, indent=2)

    # ── Pipeline principal ────────────────────────────────────────────────────
    def ejecutar_pipeline_completo(
        self, demo_uno: bool = False, semilla: Optional[int] = None,
        inicio: int = 0, fin: Optional[int] = None
    ):
        imprimir_tabla_rangos()

        df = self.comprension.cargar_datos()
        random.seed(semilla)

        # ── Modo demo (1 conversación aleatoria) ──────────────────────────────
        if demo_uno:
            codigos = df["codigo"].unique().tolist()
            if not codigos:
                raise ValueError("No se encontraron códigos de conversación.")
            cod_sel = random.choice(codigos)
            df_sel  = df[df["codigo"] == cod_sel].sort_values("orden")

            self.comprension.df = df
            self.comprension.analizar_corpus()
            self.comprension.guardar_estadisticas(config.RUTA_ESTADISTICAS)

            conv_proc = self.preparacion.procesar_conversacion(df_sel)
            convs     = [conv_proc]
            self.convs_procesadas = convs

            config.TIPOS_INCIDENTE = [str(conv_proc["tipo_incidente"])]
            config.CLAVES_URGENCIA = [str(conv_proc["clave"]).lower()]

            self._imprimir_resumen_conv(conv_proc, "[MODO DEMO]")

        # ── Modo completo ─────────────────────────────────────────────────────
        else:
            self.comprension.df = df
            self.comprension.analizar_corpus()
            self.comprension.guardar_estadisticas(config.RUTA_ESTADISTICAS)

            convs = self.preparacion.procesar_corpus_completo(df)
            self.convs_procesadas = convs

        kpi_corpus = float(np.mean([c["kpi"] for c in convs])) if convs else 0.0
        rng_corpus = rango_kpi(kpi_corpus)
        print(f"\n  KPI medio del corpus: {kpi_corpus:.4f}  ({rng_corpus['nombre']})")

        # ── Preguntas GENÉRICAS ───────────────────────────────────────────────
        #print("\n" + "-" * 70)
        #print("GENERACIÓN DE PREGUNTAS GENÉRICAS")
        #print("-" * 70)

        #for tipo in config.TIPOS_INCIDENTE:
         #   self.resultados["preguntas_genericas"][tipo] = {}
          #  for clave in config.CLAVES_URGENCIA:
           #     n_preg, info_n = self.generativo.calc_n_genericas(clave, kpi_corpus)
            #    print(
             #       f"\n  {tipo} | {clave.upper()}"
              #      f"  →  KPI={kpi_corpus:.4f} ({info_n['rango']})"
               #     f"  |  Base={info_n['base']} + Extra KPI={info_n['extra_kpi']}"
                #    f"  =  {n_preg} preguntas"
                #)
                #preg, _ = self.generativo.generar_preguntas_genericas(
                 #   tipo, clave, kpi_corpus
                #)
                #self.resultados["preguntas_genericas"][tipo][clave] = preg
                #for idx, p in enumerate(preg, 1):
                 #   print(f"    {idx}. {p}")

        # ── Preguntas CONTEXTUALES ────────────────────────────────────────────
        print("\n" + "-" * 70)
        print("GENERACIÓN Y EVALUACIÓN DE PREGUNTAS CONTEXTUALES")
        print("-" * 70)

        convs_ej = convs[:1] if demo_uno else convs[inicio:fin]

        for i, c in enumerate(convs_ej, 1):
            kpi     = c.get("kpi", 0.0)
            clave   = str(c.get("clave", "verde")).lower()
            num_amb = int(c.get("num_turnos_ambiguos", 0))
            n_ctx, info_ctx = self.generativo.calc_n_contextuales(clave, kpi, num_amb)

            print(f"\n  ── Ejemplo {i} ─────────────────────────────────────")
            print(f"  Código             : {c['codigo']}")
            print(f"  Tipo               : {c['tipo_incidente']}")
            print(f"  Clave              : {clave.upper()}")
            print(f"  Turnos ambiguos    : {num_amb}")
            print(f"  Palabras alertante : {c['n_palabras_alertante']}")
            print(f"  KPI                : {kpi:.4f}  →  {c['rango_kpi']}")
            print(f"  Preguntas ctx.     : {n_ctx}  (cálculo: {info_ctx})")

            tipos_disp = {
                ETIQUETAS_TIPO_AMB.get(k, k): v
                for k, v in c.get("tipos_ambiguedad_conv", {}).items() if v > 0
            }
            print(f"  Tipos de ambigüedad: {tipos_disp}")

            # Variables inicializadas para el bloque sin-ambigüedad
            preg_ctx        = []
            preg_claude     = []
            scores_claude   = []
            justificacion   = ""
            resumen_ctx     = ""
            preg_bert       = []
            scores_bert     = []
            preg_ordenadas  = []
            scores_relevancia = []
            detalle_fusion  = []

            if n_ctx <= 0:
                print("  → Sin ambigüedad. No se generan preguntas contextuales.")

            else:
                # ── Generación ─────────────────────────────────────────────
                preg_ctx, _, resumen_ctx = self.generativo.generar_preguntas_contextuales(c)

                # ── Evaluación 3b: Claude (juicio razonado) ────────────────
                print("  [3b] Evaluando relevancia con Claude…")
                preg_claude, scores_claude, justificacion = self.evaluador.evaluar_y_reordenar(
                    resumen_contexto = resumen_ctx,
                    preguntas        = preg_ctx,
                    tipo_incidente   = c["tipo_incidente"],
                    clave            = clave,
                )
                print(f"       Criterio Claude: {justificacion}")

                # ── Evaluación 3c: BERT (similitud semántica) ──────────────
                print("  [3c] Evaluando similitud semántica con BERT…")
                preg_bert, scores_bert = self.evaluador_bert.evaluar(
                    resumen_contexto = resumen_ctx,
                    preguntas        = preg_ctx,
                )
                top_bert = ", ".join(f"{s:.4f}" for s in scores_bert[:4])
                print(f"       Scores BERT (top-{min(4, len(scores_bert))}): {top_bert}")

                # ── Fusión 3d: score final ponderado ───────────────────────
                print("  [3d] Fusionando scores Claude + BERT…")
                preg_ordenadas, scores_relevancia, detalle_fusion = self.fusion.fusionar(
                    preguntas_orig   = preg_ctx,
                    preguntas_claude = preg_claude,
                    scores_claude    = scores_claude,
                    preguntas_bert   = preg_bert,
                    scores_bert      = scores_bert,
                )
                top3 = ", ".join(f"{d['score_final']:.4f}" for d in detalle_fusion[:3])
                print(f"       Score final fusionado (top-3): {top3}")

            # ── Imprimir ranking final ─────────────────────────────────────
            print(f"\n  Ranking final ({len(preg_ordenadas)} preguntas):")
            for j, p in enumerate(preg_ordenadas or preg_ctx, 1):
                sc_str = ""
                if j - 1 < len(scores_relevancia):
                    sc = scores_relevancia[j - 1]
                    # Buscar desglose en detalle_fusion
                    det = next(
                        (d for d in detalle_fusion if d["pregunta"] == p), None
                    )
                    if det:
                        sc_str = (
                            f"  [final={det['score_final']:.4f} | "
                            f"claude={det['score_claude']:.4f} | "
                            f"bert={det['score_bert']:.4f}]"
                        )
                    else:
                        sc_str = f"  [score={sc:.4f}]"
                marca = " ◄ RECOMENDADA" if j == 1 else ""
                print(f"    {j}.{sc_str} {p}{marca}")

            # ── Guardar en resultados ──────────────────────────────────────
            self.resultados["ejemplos_contextuales"].append({
                "codigo":                          c["codigo"],
                "tipo_incidente":                  c["tipo_incidente"],
                "clave":                           c["clave"],
                "num_turnos":                      len(c["turnos"]),
                "num_turnos_ambiguos":             num_amb,
                "n_palabras_alertante":            c["n_palabras_alertante"],
                "kpi":                             kpi,
                "rango_kpi":                       c["rango_kpi"],
                "tipos_ambiguedad":                c.get("tipos_ambiguedad_conv", {}),
                "n_ctx":                           int(n_ctx),
                "info_calculo_ctx":                info_ctx,
                "resumen_contexto_anonimo":        resumen_ctx,
                # GPT-OSS
                "preguntas_generadas":             preg_ctx,
                # Claude
                "preguntas_ordenadas_claude":      preg_claude,
                "scores_claude":                   scores_claude,
                "justificacion_orden":             justificacion,
                # BERT
                "preguntas_ordenadas_bert":        preg_bert,
                "scores_bert":                     scores_bert,
                # Fusión final
                "preguntas_ordenadas_relevancia":  preg_ordenadas,   # ← ranking definitivo
                "scores_relevancia":               scores_relevancia,
                "detalle_fusion":                  detalle_fusion,
                # Recomendación final
                "pregunta_recomendada":            preg_ordenadas[0] if preg_ordenadas else "",
                "score_pregunta_recomendada":      scores_relevancia[0] if scores_relevancia else None,
            })

        self.guardar_resultados()
        self.exportar_csv()

        print("\n" + "=" * 70)
        print("PIPELINE COMPLETADO")
        print("=" * 70)
        print(f"  JSON        : {config.RUTA_SALIDA_JSON}")
        print(f"  Estadísticas: {config.RUTA_ESTADISTICAS}")

    # ── Helper visual ─────────────────────────────────────────────────────────
    @staticmethod
    def _imprimir_resumen_conv(conv: Dict, etiqueta: str = ""):
        w = 70
        print(f"\n{'=' * w}")
        print(f"{etiqueta} Conversación seleccionada:")
        print(f"  Código             : {conv['codigo']}")
        print(f"  Tipo               : {conv['tipo_incidente']}")
        print(f"  Clave              : {conv['clave'].upper()}")
        print(f"  Turnos             : {len(conv['turnos'])}")
        print(f"  Turnos ambiguos    : {conv['num_turnos_ambiguos']}")
        print(f"  Palabras alertante : {conv['n_palabras_alertante']}")
        print(f"  KPI                : {conv['kpi']:.4f}  ({conv['rango_kpi']})")
        print("=" * w)

    # ── Exportar CSVs ─────────────────────────────────────────────────────────
    def exportar_csv(self):
        """
        Genera 7 CSVs organizados para visualización y análisis en tesis.
        Todos los CSVs están ordenados por codigo (y ranking donde aplica)
        para facilitar la lectura secuencial por conversación.

        Mejoras respecto a v2:
        - resumen_conversaciones: agrega resumen_contexto_anonimo y pregunta_recomendada
        - turnos_ambiguedad: agrega tipo_incidente, clave y kpi_densidad para filtrado
        - preguntas_genericas: agrega n_pregunta dentro del grupo y n_preg_total_grupo
        - preguntas_contextuales: agrega orden_original y resumen_contexto_anonimo
        - preguntas_ordenadas_relevancia (Claude): reorganiza columnas, pregunta al final
        - preguntas_ranking_bert: reorganiza columnas, pregunta al final
        - preguntas_ranking_fusion: elimina columnas de peso (constantes), agrega
          resumen_contexto_anonimo al inicio y reorganiza para lectura de izquierda a derecha
        """

        # ── 1) Resumen por conversación ───────────────────────────────────────
        # Una fila por conversación. Incluye contexto anónimo y pregunta recomendada
        # para que sea autocontenido sin necesidad de cruzar con otros archivos.
        filas_conv = []
        for ej in self.resultados["ejemplos_contextuales"]:
            t  = ej.get("tipos_ambiguedad", {})
            nt = ej["num_turnos"]
            na = ej["num_turnos_ambiguos"]
            filas_conv.append({
                # ── Identificación ──────────────────────────────────────────
                "codigo":                   ej["codigo"],
                "tipo_incidente":           ej["tipo_incidente"],
                "clave":                    ej["clave"],
                # ── Métricas de la conversación ─────────────────────────────
                "num_turnos":               nt,
                "num_turnos_ambiguos":      na,
                "porc_ambiguedad":          round(na / nt * 100, 2) if nt else 0,
                "n_palabras_alertante":     ej["n_palabras_alertante"],
                "kpi_densidad":             ej["kpi"],
                "rango_kpi":                ej["rango_kpi"],
                # ── Tipos de ambigüedad léxica ──────────────────────────────
                "amb_deixis":               t.get("deixis", 0),
                "amb_vaguedad":             t.get("vaguedad", 0),
                "amb_incertidumbre":        t.get("incertidumbre", 0),
                "amb_tiempo_vago":          t.get("tiempo_vago", 0),
                "amb_ubi_incompleta":       t.get("ubi_incompleta", 0),
                # ── Tipos de ambigüedad sintáctica ──────────────────────────
                "amb_sin_sujeto":           t.get("sin_sujeto", 0),
                "amb_preposicion":          t.get("preposicion_ambigua", 0),
                "amb_modificador":          t.get("modificador_temporal", 0),
                "amb_pronombre":            t.get("pronombre_ambiguo", 0),
                "amb_coordinacion":         t.get("coordinacion_ambigua", 0),
                # ── Preguntas generadas ─────────────────────────────────────
                "n_preg_ctx_generadas":     len(ej["preguntas_generadas"]),
                # ── Contexto y recomendación (columnas nuevas) ───────────────
                "resumen_contexto_anonimo": ej.get("resumen_contexto_anonimo", ""),
                "pregunta_recomendada":     ej.get("pregunta_recomendada", ""),
                "score_pregunta_recomendada": ej.get("score_pregunta_recomendada", None),
            })
        (pd.DataFrame(filas_conv)
           .sort_values("codigo")
           .to_csv("resumen_conversaciones.csv", index=False, encoding="utf-8"))

        # ── 2) Turnos ambiguos ────────────────────────────────────────────────
        # Una fila por turno con señal de ambigüedad.
        # Agrega tipo_incidente, clave y kpi_densidad para filtrar sin cruzar archivos.
        conv_meta = {
            c["codigo"]: {
                "tipo_incidente": c["tipo_incidente"],
                "clave":          c["clave"],
                "kpi_densidad":   c["kpi"],
            }
            for c in self.convs_procesadas
        }
        filas_t = []
        for conv in self.convs_procesadas:
            meta = conv_meta.get(conv["codigo"], {})
            for t in conv["turnos"]:
                if t["ambiguedad"]["es_ambiguo"]:
                    lex = t["ambiguedad"].get("conteos_lexicos", {})
                    filas_t.append({
                        # ── Identificación ──────────────────────────────────
                        "codigo":           conv["codigo"],
                        "tipo_incidente":   meta.get("tipo_incidente", ""),
                        "clave":            meta.get("clave", ""),
                        "kpi_densidad":     meta.get("kpi_densidad", 0.0),
                        # ── Turno ───────────────────────────────────────────
                        "orden":            t["orden"],
                        "rol":              t["rol"],
                        "n_tokens":         t["n_tokens"],
                        # ── Ambigüedad ──────────────────────────────────────
                        "amb_score":        t["ambiguedad"]["amb_score"],
                        "tipos_ambiguedad": ", ".join(t["ambiguedad"]["tipos"]),
                        "n_tipos":          len(t["ambiguedad"]["tipos"]),
                        # ── Detalle léxico por categoría ─────────────────────
                        "lex_deixis":           lex.get("deixis", 0),
                        "lex_vaguedad":         lex.get("vaguedad", 0),
                        "lex_incertidumbre":    lex.get("incertidumbre", 0),
                        "lex_tiempo_vago":      lex.get("tiempo_vago", 0),
                        "lex_ubi_incompleta":   lex.get("ubi_incompleta", 0),
                        # ── Texto ────────────────────────────────────────────
                        "texto_original":   t["texto_original"],
                        "detalles":         "; ".join(t["ambiguedad"]["detalles"]),
                    })
        (pd.DataFrame(filas_t)
           .sort_values(["codigo", "orden"])
           .to_csv("turnos_ambiguedad.csv", index=False, encoding="utf-8"))

        # ── 3) Preguntas genéricas ────────────────────────────────────────────
        # Una fila por pregunta. Agrega n_pregunta y n_preg_total_grupo
        # para saber la posición dentro del grupo tipo×clave.
        ORDEN_CLAVES = ["verde", "amarilla", "naranja", "roja"]
        filas_g = []
        for tipo in config.TIPOS_INCIDENTE:
            claves_dict = self.resultados["preguntas_genericas"].get(tipo, {})
            for clave in ORDEN_CLAVES:
                preg_lista = claves_dict.get(clave, [])
                n_total = len(preg_lista)
                for idx, p in enumerate(preg_lista, 1):
                    filas_g.append({
                        "tipo_incidente":    tipo,
                        "clave":             clave,
                        "n_pregunta":        idx,
                        "n_preg_total_grupo": n_total,
                        "pregunta":          p,
                    })
        (pd.DataFrame(filas_g)
           .to_csv("preguntas_genericas.csv", index=False, encoding="utf-8"))

        # ── 4) Preguntas contextuales (orden original GPT-OSS) ────────────────
        # Una fila por pregunta en el orden en que GPT-OSS las generó.
        # Agrega orden_original y resumen_contexto_anonimo para contexto completo.
        filas_c = []
        for ej in self.resultados["ejemplos_contextuales"]:
            resumen = ej.get("resumen_contexto_anonimo", "")
            for idx, p in enumerate(ej["preguntas_generadas"], 1):
                filas_c.append({
                    # ── Identificación ──────────────────────────────────────
                    "codigo":                   ej["codigo"],
                    "tipo_incidente":           ej["tipo_incidente"],
                    "clave":                    ej["clave"],
                    "kpi_densidad":             ej["kpi"],
                    "rango_kpi":                ej["rango_kpi"],
                    "num_turnos_ambiguos":      ej["num_turnos_ambiguos"],
                    # ── Pregunta ─────────────────────────────────────────────
                    "orden_original":           idx,
                    "n_preg_total":             ej["n_ctx"],
                    # ── Contexto ─────────────────────────────────────────────
                    "resumen_contexto_anonimo": resumen,
                    "pregunta":                 p,
                })
        (pd.DataFrame(filas_c)
           .sort_values(["codigo", "orden_original"])
           .to_csv("preguntas_contextuales.csv", index=False, encoding="utf-8"))

        # ── 5) Ranking Claude (LLM-as-Judge) ──────────────────────────────────
        # Una fila por pregunta ordenada por score_claude descendente.
        # Columnas reorganizadas: identificación → scores → pregunta → justificación.
        filas_r = []
        for ej in self.resultados["ejemplos_contextuales"]:
            ordenadas = ej.get("preguntas_ordenadas_claude") or ej["preguntas_generadas"]
            sc_list   = ej.get("scores_claude", [])
            resumen   = ej.get("resumen_contexto_anonimo", "")
            just      = ej.get("justificacion_orden", "")
            for rk, p in enumerate(ordenadas, 1):
                filas_r.append({
                    # ── Identificación ──────────────────────────────────────
                    "codigo":                   ej["codigo"],
                    "tipo_incidente":           ej["tipo_incidente"],
                    "clave":                    ej["clave"],
                    "kpi_densidad":             ej["kpi"],
                    "rango_kpi":                ej["rango_kpi"],
                    "num_turnos_ambiguos":      ej["num_turnos_ambiguos"],
                    "n_preg_total":             ej["n_ctx"],
                    # ── Ranking ──────────────────────────────────────────────
                    "ranking_claude":           rk,
                    "es_recomendada_claude":    rk == 1,
                    "score_claude":             sc_list[rk - 1] if rk - 1 < len(sc_list) else None,
                    # ── Pregunta y contexto ───────────────────────────────────
                    "resumen_contexto_anonimo": resumen,
                    "pregunta":                 p,
                    "justificacion_orden":      just,
                })
        (pd.DataFrame(filas_r)
           .sort_values(["codigo", "ranking_claude"])
           .to_csv("preguntas_ordenadas_relevancia.csv", index=False, encoding="utf-8"))

        # ── 6) Ranking BERT (similitud semántica) ─────────────────────────────
        # Una fila por pregunta ordenada por score_bert descendente.
        filas_b = []
        for ej in self.resultados["ejemplos_contextuales"]:
            ordenadas = ej.get("preguntas_ordenadas_bert") or ej["preguntas_generadas"]
            sc_list   = ej.get("scores_bert", [])
            resumen   = ej.get("resumen_contexto_anonimo", "")
            for rk, p in enumerate(ordenadas, 1):
                filas_b.append({
                    # ── Identificación ──────────────────────────────────────
                    "codigo":                   ej["codigo"],
                    "tipo_incidente":           ej["tipo_incidente"],
                    "clave":                    ej["clave"],
                    "kpi_densidad":             ej["kpi"],
                    "rango_kpi":                ej["rango_kpi"],
                    "num_turnos_ambiguos":      ej["num_turnos_ambiguos"],
                    "n_preg_total":             ej["n_ctx"],
                    # ── Ranking ──────────────────────────────────────────────
                    "ranking_bert":             rk,
                    "es_recomendada_bert":      rk == 1,
                    "score_bert":               sc_list[rk - 1] if rk - 1 < len(sc_list) else None,
                    # ── Pregunta y contexto ───────────────────────────────────
                    "resumen_contexto_anonimo": resumen,
                    "pregunta":                 p,
                })
        (pd.DataFrame(filas_b)
           .sort_values(["codigo", "ranking_bert"])
           .to_csv("preguntas_ranking_bert.csv", index=False, encoding="utf-8"))

        # ── 7) Ranking fusionado Claude + BERT (ranking definitivo) ───────────
        # Una fila por pregunta ordenada por score_final descendente.
        # Se eliminan w_claude y w_bert (constantes, documentadas en metadata JSON).
        # Orden de columnas: identificación → contexto → ranking → scores → pregunta.
        filas_f = []
        for ej in self.resultados["ejemplos_contextuales"]:
            resumen = ej.get("resumen_contexto_anonimo", "")
            just    = ej.get("justificacion_orden", "")
            for rk, d in enumerate(ej.get("detalle_fusion", []), 1):
                filas_f.append({
                    # ── Identificación ──────────────────────────────────────
                    "codigo":                   ej["codigo"],
                    "tipo_incidente":           ej["tipo_incidente"],
                    "clave":                    ej["clave"],
                    "kpi_densidad":             ej["kpi"],
                    "rango_kpi":                ej["rango_kpi"],
                    "num_turnos_ambiguos":      ej["num_turnos_ambiguos"],
                    "n_preg_total":             ej["n_ctx"],
                    # ── Contexto anónimo ──────────────────────────────────────
                    "resumen_contexto_anonimo": resumen,
                    # ── Ranking y scores ──────────────────────────────────────
                    "ranking_fusion":           rk,
                    "es_recomendada":           rk == 1,
                    "score_final":              d["score_final"],
                    "score_claude":             d["score_claude"],
                    "score_bert":               d["score_bert"],
                    # ── Pregunta y justificación ──────────────────────────────
                    "pregunta":                 d["pregunta"],
                    "justificacion_claude":     just,
                })
        (pd.DataFrame(filas_f)
           .sort_values(["codigo", "ranking_fusion"])
           .to_csv("preguntas_ranking_fusion.csv", index=False, encoding="utf-8"))

        print("\n✓ CSV exportados:")
        print("  - resumen_conversaciones.csv          (1 fila/conv · KPI · tipos · recomendada)")
        print("  - turnos_ambiguedad.csv               (1 fila/turno ambiguo · score · detalle léxico)")
        print("  - preguntas_genericas.csv             (28 grupos tipo×clave · n_pregunta)")
        print("  - preguntas_contextuales.csv          (orden original GPT-OSS · resumen)")
        print("  - preguntas_ordenadas_relevancia.csv  (ranking Claude · score_claude)")
        print("  - preguntas_ranking_bert.csv          (ranking BERT · score_bert)")
        print("  - preguntas_ranking_fusion.csv     ◄  ranking definitivo · score_final · es_recomendada")


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================

def main():
    print(
        """
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║      SISTEMA DE GENERACIÓN DE PREGUNTAS ACLARATORIAS  v3             ║
║                     ECU 911 – ECUADOR                                ║
║                                                                      ║
║  KPI logarítmico de ambigüedad  ·  Metodología CRISP-DM              ║
║  Evaluación: Claude (LLM-as-Judge) + BERT (similitud semántica)      ║
║  Ranking final: fusión ponderada Claude 65 % · BERT 35 %             ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
"""
    )

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--demo_uno", action="store_true",
        help="Procesa 1 conversación aleatoria (modo rápido).",
    )
    parser.add_argument(
        "--sem", type=int, default=None,
        help="Semilla para reproducibilidad (por defecto, aleatoria).",
    )
    parser.add_argument(
        "--input", default=None,
        help="Ruta del CSV de conversaciones (por defecto: variable "
             "RUTA_CONVERSACIONES o conv_seleccionadas.csv junto al script).",
    )
    parser.add_argument(
        "--outdir", default="outputs",
        help="Carpeta de salida para JSON/CSV (por defecto: ./outputs, ignorada por Git).",
    )
    parser.add_argument("--start", type=int, default=0,
                        help="Índice inicial de conversaciones a procesar.")
    parser.add_argument("--end", type=int, default=None,
                        help="Índice final (exclusivo). Por defecto: todas.")
    args = parser.parse_args()

    if args.input:
        config.RUTA_CONVERSACIONES = os.path.abspath(args.input)
    os.makedirs(args.outdir, exist_ok=True)
    os.chdir(args.outdir)

    try:
        sistema = SistemaCompleto()
        sistema.ejecutar_pipeline_completo(
            demo_uno=args.demo_uno, semilla=args.sem,
            inicio=args.start, fin=args.end,
        )
    except KeyboardInterrupt:
        print("\n\nEjecución interrumpida por el usuario.")
    except Exception as e:
        import traceback
        print(f"\n\nError crítico: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()