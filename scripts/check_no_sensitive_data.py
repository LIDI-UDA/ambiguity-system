#!/usr/bin/env python
"""Pre-commit / CI guard: fail if the repository contains anything that looks like private data.

Checks: (1) forbidden file names, (2) CSV files outside the allow-list, (3) internal IPs,
(4) API-key-like strings, (5) absolute home paths, (6) CSVs with a free-text 'texto'/'text'
column that are not the clearly synthetic sample.
Usage: python scripts/check_no_sensitive_data.py
"""
import os, re, sys, csv
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ALLOWED_CSV = {'data/synthetic_conversations.csv', 'annotation/annotation_template.csv'}
FORBID_NAMES = re.compile(r'(conv_seleccionadas|turns2?\.csv|annotation_sample|preguntas_.*\.csv|resumen_conversaciones|turnos_ambiguedad)', re.I)
PATTERNS = {
    'internal IP': re.compile(r'\b(10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b'),
    'API key': re.compile(r'(sk-or-[A-Za-z0-9_-]{16,}|sk-[A-Za-z0-9]{32,}|sk-ant-[A-Za-z0-9_-]{16,})'),
    'absolute path': re.compile(r'(/home/[a-z0-9_]+/|/Users/[A-Za-z0-9_]+/|C:\\\\Users\\\\)'),
}
SKIP_DIRS = {'.git', '__pycache__', '.pytest_cache'}
SKIP_FILES = {'check_no_sensitive_data.py', '.gitignore'}
bad = []
for dp, dn, fn in os.walk(ROOT):
    dn[:] = [d for d in dn if d not in SKIP_DIRS]
    for f in fn:
        p = os.path.join(dp, f); rel = os.path.relpath(p, ROOT).replace(os.sep, '/')
        if f in SKIP_FILES: continue
        if FORBID_NAMES.search(f) and rel not in ALLOWED_CSV and not f.endswith('.py'): bad.append(f'forbidden file name: {rel}')
        if f.lower().endswith('.csv') and rel not in ALLOWED_CSV: bad.append(f'CSV not in allow-list: {rel}')
        if rel in ALLOWED_CSV:
            with open(p, encoding='utf-8') as fh:
                for r in csv.DictReader(fh):
                    if 'synthetic' not in ' '.join(r.values()).lower() and rel.startswith('data/') and 'S0' not in str(r.get('codigo', '')):
                        bad.append(f'{rel}: row does not look synthetic'); break
        if f.lower().endswith(('.py', '.md', '.txt', '.yml', '.yaml', '.tex', '.cfg', '.toml', '.example', '.cff', '.json')):
            txt = open(p, encoding='utf-8', errors='ignore').read()
            for k, rx in PATTERNS.items():
                m = rx.search(txt)
                if m: bad.append(f'{k} in {rel}: {m.group(0)[:30]}')
if bad:
    print('SENSITIVE-DATA CHECK FAILED'); [print(' -', b) for b in bad]; sys.exit(1)
print('OK: no private data patterns found')
