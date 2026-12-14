#!/usr/bin/env python
"""Deterministic detection + audit of the rule-based detector (paper Sections 4.1-4.3).

Usage:
    python analysis/run_audit.py --input PATH_TO_PRIVATE_CORPUS.csv --outdir outputs/audit

Reads the (private) corpus and writes ONLY text-free outputs:
    turns_flags.csv  one row per turn, cue counts and flags (no transcript text)
    conv.csv         one row per conversation (KPI, range, ...)
    results.json     aggregate statistics used in Tables 4-7 and Figures 2-4, 8
"""
import argparse, json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import detector as D

TIPO = {'Seguridad Ciudadana': 'Citizen Security', 'Gestion Sanitaria': 'Health Management',
        'Transito y Movilidad': 'Traffic & Mobility', 'Gestion de Siniestros': 'Accident Management',
        'Servicios Municipales': 'Municipal Services', 'Servicio Militar': 'Military Service'}
CLAVE = {'roja': 'Red', 'naranja': 'Orange', 'verde': 'Green', 'amarilla': 'Yellow'}
SIG = ['sint_sin_sujeto', 'lex_tiempo_vago', 'lex_deixis', 'sint_coordinacion_ambigua', 'lex_vaguedad',
       'sint_pronombre_ambiguo', 'lex_incertidumbre', 'sint_modificador_temporal',
       'sint_preposicion_ambigua', 'lex_ubi_incompleta']


def conv_table(t, alpha=D.ALPHA):
    g = t.groupby('codigo')
    c = pd.DataFrame({'amb': g.amb_score.sum(), 'tipo': g.tipo_en.first(), 'clave': g.clave_en.first(),
                      'pct_amb': g.is_amb.mean(), 'nturns': g.size(), 'words': g.n_words.sum()})
    c['nA'] = t[t.rol == 'A'].groupby('codigo').n_words.sum()
    c['kpi'] = [D.kpi(a, n, alpha) for a, n in zip(c.amb, c.nA)]
    c['rng'] = c.kpi.map(D.kpi_range)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True, help='private corpus CSV (codigo, rol, orden, texto, clave, tipo_incidente, info_caso)')
    ap.add_argument('--outdir', default='outputs/audit')
    ap.add_argument('--spacy-model', default='es_core_news_md')
    a = ap.parse_args()
    import spacy
    nlp = spacy.load(a.spacy_model)
    os.makedirs(a.outdir, exist_ok=True)
    raw = pd.read_csv(a.input, dtype={'codigo': str})
    rows = []
    for r in raw.itertuples():
        rec = D.analyze_turn(r.texto, nlp)
        rec.update(codigo=r.codigo, rol=r.rol, orden=int(r.orden), tipo=r.tipo_incidente,
                   clave=str(r.clave).replace('clave ', '').strip())
        rows.append(rec)
    t = pd.DataFrame(rows)
    t['tipo_en'] = t.tipo.map(TIPO).fillna(t.tipo)
    t['clave_en'] = t.clave.map(CLAVE).fillna(t.clave)
    t.to_csv(os.path.join(a.outdir, 'turns_flags.csv'), index=False)   # NO transcript text
    c = conv_table(t)
    c.to_csv(os.path.join(a.outdir, 'conv.csv'))

    R = {'n_conv': len(c), 'n_turns': len(t), 'turns_A': int((t.rol == 'A').sum()), 'turns_O': int((t.rol == 'O').sum()),
         'words_mean': c.words.mean(), 'words_sd': c.words.std(), 'words_min': int(c.words.min()), 'words_max': int(c.words.max()),
         'pct_amb_turns_all': t.is_amb.mean(), 'pct_amb_turns_A': t[t.rol == 'A'].is_amb.mean(),
         'pct_amb_turns_O': t[t.rol == 'O'].is_amb.mean(), 'conv_pct_amb_mean': c.pct_amb.mean()}
    tot = t[SIG].sum(); R['signals'] = tot.to_dict(); R['signals_total'] = int(tot.sum())
    R['signals_A_share'] = float(t[t.rol == 'A'][SIG].sum().sum() / tot.sum())
    R['kpi_mean'] = c.kpi.mean(); R['kpi_sd'] = c.kpi.std(); R['kpi_share_040_060'] = float(((c.kpi >= .4) & (c.kpi < .6)).mean())
    R['rng_counts'] = c.rng.value_counts().to_dict()
    R['by_type_table'] = c.groupby('tipo').agg(n=('kpi', 'size'), kpi=('kpi', 'mean'), pct=('pct_amb', 'mean'), sig=('amb', 'sum')).to_dict('index')
    big = [g.kpi.values for _, g in c.groupby('tipo') if len(g) >= 9]
    if len(big) > 1: R['kw_type'] = dict(stats.kruskal(*big)._asdict())
    keys = [g.kpi.values for _, g in c.groupby('clave') if len(g) >= 10]
    if len(keys) > 1: R['kw_key'] = dict(stats.kruskal(*keys)._asdict())
    R['rho_kpi_words'] = stats.spearmanr(c.kpi, c.nA).statistic
    ss = t[t.sint_sin_sujeto > 0]
    R['sin_sujeto_turns'] = len(ss); R['sin_sujeto_verbless_share'] = float(ss.verbless.mean()); R['sin_sujeto_A_share'] = float((ss.rol == 'A').mean())
    R['ya_turns'] = int(t.has_ya.sum()); R['ya_turns_operator'] = int(((t.has_ya == 1) & (t.rol == 'O')).sum())
    R['tiempo_vago_cues'] = int(t.lex_tiempo_vago.sum())
    # --- robustness variants (Table 7)
    def variant(score):
        tt = t.copy(); tt['amb_score'] = score; tt['is_amb'] = (score > 0).astype(int); return conv_table(tt)
    base = c.kpi; rows = []
    for name, sc in [('Released rules', t.amb_score), ('No marker ya', t.amb_score - t.has_ya),
                     ('No verbless fragments', t.amb_score - t.sint_sin_sujeto * t.verbless),
                     ('Both refinements', t.amb_score - t.has_ya - t.sint_sin_sujeto * t.verbless),
                     ('No coordination', t.amb_score - t.sint_coordinacion_ambigua),
                     ('Caller-turn cues only', t.amb_score * (t.rol == 'A'))]:
        cc = variant(sc)
        rows.append(dict(variant=name, signals=int(cc.amb.sum()), kpi_mean=cc.kpi.mean(), kpi_sd=cc.kpi.std(),
                         **{f'pct_{k}': float((cc.rng == k).mean()) for k in ['Low', 'Medium', 'High']},
                         rho=stats.spearmanr(base, cc.kpi.reindex(base.index)).statistic))
    R['variants'] = rows
    R['alpha'] = []
    for al in [5, 10, 20, 40, 80]:
        cc = conv_table(t, al)
        R['alpha'].append(dict(alpha=al, kpi_mean=cc.kpi.mean(), **{k: float((cc.rng == k).mean()) for k in ['No ambiguity', 'Low', 'Medium', 'High', 'Critical']}))
    json.dump(R, open(os.path.join(a.outdir, 'results.json'), 'w'), indent=1, default=float)
    print(f"OK: {len(c)} conversations, {len(t)} turns, {R['signals_total']} cues -> {a.outdir}")


if __name__ == '__main__':
    main()
