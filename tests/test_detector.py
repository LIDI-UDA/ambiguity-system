"""Unit tests on synthetic strings only (no real data). Run: pytest -q"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
import pytest
import detector as D

spacy = pytest.importorskip('spacy')
try:
    NLP = spacy.load('es_core_news_md')
except OSError:
    pytest.skip('spaCy model es_core_news_md not installed', allow_module_level=True)


def test_kpi_bounds_and_monotonic():
    assert D.kpi(0, 100) == 0.0
    assert D.kpi(1000, 10) == 1.0
    assert D.kpi(5, 100) < D.kpi(10, 100) < D.kpi(20, 100)
    assert D.kpi(3, 0) == 0.0


def test_kpi_matches_paper_formula():
    import math
    assert abs(D.kpi(10, 100) - math.log(1 + 0.1 * 20) / math.log(21)) < 1e-12


def test_ranges():
    assert D.kpi_range(0.05) == 'No ambiguity'
    assert D.kpi_range(0.45) == 'Medium'
    assert D.kpi_range(0.6) == 'High'
    assert D.kpi_range(0.95) == 'Critical'


def test_deixis_detected():
    r = D.analyze_turn('hay una pelea aqui cerca', NLP)
    assert r['lex_deixis'] == 1 and r['is_amb'] == 1


def test_ya_marker_is_flagged_by_released_rules():
    # documents the audited behaviour (Section 4.2): discourse marker counted as temporal vagueness
    r = D.analyze_turn('ya senor le enviamos la unidad', NLP)
    assert r['has_ya'] == 1 and r['lex_tiempo_vago'] == 1


def test_clean_turn_not_flagged():
    r = D.analyze_turn('el vehiculo rojo choco contra el poste frente a la escuela', NLP)
    assert r['lex_deixis'] == 0 and r['lex_vaguedad'] == 0


def test_normalize():
    assert D.normalize('HOLA, Señor 123!') == 'hola señor'
