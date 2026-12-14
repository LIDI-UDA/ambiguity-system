#!/usr/bin/env python
"""Draw a stratified sample of caller turns for manual validation (Section 6, future work).

Reads the PRIVATE corpus and writes a LOCAL file containing transcript text.
The output path is git-ignored; NEVER commit or share it without manual de-identification
(real corpora contain personal names, street names and house references).
Usage: python analysis/make_annotation_sample.py --input private.csv --out outputs/annotation_sample_private.csv --n 150 --seed 0
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, spacy
import detector as D

ap = argparse.ArgumentParser(); ap.add_argument('--input', required=True); ap.add_argument('--out', default='outputs/annotation_sample_private.csv')
ap.add_argument('--n', type=int, default=150); ap.add_argument('--seed', type=int, default=0); a = ap.parse_args()
nlp = spacy.load('es_core_news_md'); d = pd.read_csv(a.input, dtype={'codigo': str}); d = d[d.rol == 'A'].copy()
d['detector_flag'] = [D.analyze_turn(t, nlp)['is_amb'] for t in d.texto]
half = a.n // 2
s = pd.concat([d[d.detector_flag == 1].sample(half, random_state=a.seed), d[d.detector_flag == 0].sample(a.n - half, random_state=a.seed)]).sample(frac=1, random_state=a.seed)
s = s[['codigo', 'rol', 'orden', 'texto', 'detector_flag']].reset_index(drop=True); s.insert(0, 'sample_id', range(1, len(s) + 1))
for c in ['annotator_1_ambiguous', 'annotator_2_ambiguous', 'annotator_1_cue_type', 'annotator_2_cue_type', 'notes']: s[c] = ''
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True); s.to_csv(a.out, index=False)
print(f'Wrote {len(s)} rows to {a.out} (PRIVATE - contains transcript text)')
