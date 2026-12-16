"""Normalización léxica para el índice de texto (BM25) de Qdrant.

El Qdrant local (modo embebido) solo admite índices de texto con la tokenización por defecto: no aplica
``ascii_folding`` ni ``stemmer`` al consultar. Por eso la normalización la hace la aplicación, con la misma
función al indexar (``rag_istae_ingestion``, módulo ``ingestion.text_normalization``) y al consultar (este módulo).

**Contrato compartido:** este módulo y ``ingestion/text_normalization.py`` de ingestión deben producir exactamente la misma
salida; ``NORMALIZATION_CASES`` fija los casos y ambos repositorios los prueban.

Modos:
- ``none``: el texto sin cambios (índice de LB-1);
- ``fold``: minúsculas, sin tildes ni diéresis, conservando la ñ (índice de LB-2).
"""

from __future__ import annotations

import unicodedata

NORMALIZATION_VERSION = "1.0.0"
MODES = ("none", "fold")

_COMBINING_TILDE = "̃"

# (modo, entrada, salida esperada): los mismos casos en ingestión y en consulta.
NORMALIZATION_CASES: tuple[tuple[str, str, str], ...] = (
    ("none", "Titulación", "Titulación"),
    ("fold", "Titulación y MATRÍCULA", "titulacion y matricula"),
    ("fold", "Años, niño y pingüino", "años, niño y pinguino"),
    ("fold", "Constitucion", "constitucion"),
)


def fold(text: str) -> str:
    """Minúsculas y sin marcas diacríticas, salvo la tilde de la ñ (``Año`` → ``año``, ``Práctica`` → ``practica``)."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    kept = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn" or ch == _COMBINING_TILDE)
    return unicodedata.normalize("NFC", kept)


def normalize(text: str, mode: str) -> str:
    """Aplica el modo de normalización."""
    if mode == "none":
        return text
    if mode == "fold":
        return fold(text)
    raise ValueError(f"Modo de normalización desconocido: {mode!r}; use uno de {MODES}.")
