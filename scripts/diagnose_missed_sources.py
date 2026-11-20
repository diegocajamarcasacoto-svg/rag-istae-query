"""Diagnóstico de las fuentes del Gold Standard que no llegan a los 20 candidatos (solo lectura).

Para cada fuente esperada (Fuente 1/2) de las 50 preguntas, con la pregunta original:
    - posición de su mejor fragmento en la búsqueda vectorial (E5), en BM25 y en la híbrida (RRF),
      buscando hasta ``--depth`` resultados (por defecto 300);
    - vocabulario compartido entre la pregunta y el artículo esperado (sin tildes ni palabras vacías);
    - si la pregunta nombra la norma (sigla o nombre) o el número del artículo;
    - si los fragmentos del artículo nombran su propia norma;
    - qué documentos ocupan los primeros puestos en su lugar.

Escribe ``logs/diagnostico_fuentes/diagnostico.json`` y ``diagnostico.md`` (casos fuera del Top-20,
con extractos para clasificarlos a mano). No escribe en Qdrant.

    python scripts/diagnose_missed_sources.py [--depth 300]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from query.baseline import CURRENT_BASELINE as LB  # noqa: E402
from query.config import load_config  # noqa: E402
from query.hierarchy import load_catalog  # noqa: E402
from query.retrieval import bm25_search, encode_query, hybrid_search, load_e5, open_client, vector_search  # noqa: E402
from query.units import load_units  # noqa: E402

STOP = set("""a al algo ante antes como con contra cual cuales cuando de del desde donde durante e el ella ellos en entre
es esa ese eso esta este esto estos estas fue ha han hasta la las le les lo los mas me mi muy no nos o otra otro para pero
por porque que quien se sea segun ser si sin sobre su sus tal tambien te tiene tienen todo todos tras un una uno unos y ya
puede pueden debe deben cuanto cuantos cuantas cuanta caso según cómo qué cuál cuáles quién dónde está están más también""".split())


def fold(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-zñ0-9]+", fold(text)) if len(w) > 2 and w not in STOP}


def first_rank(units: list[str | None], expected: set[str]) -> int | None:
    return next((i + 1 for i, u in enumerate(units) if u in expected), None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "config/local.json")
    parser.add_argument("--depth", type=int, default=300)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "logs/diagnostico_fuentes")
    args = parser.parse_args()

    config = load_config(args.config)
    index = load_units(Path(config["units_path"]))
    catalog = load_catalog(Path(config["catalog_path"]))
    gold = json.loads((ROOT / "logs/recall_retrieve/gold_v4_unidades.json").read_text(encoding="utf-8"))
    e5 = load_e5(config)
    client = open_client(config)

    def unit_ids(points):
        out = []
        for p in points:
            u = index.unit_for_chunk((p.payload or {}).get("chunk_id"))
            out.append(u.unit_id if u else None)
        return out

    rows = []
    try:
        for item in gold:
            q = item["pregunta"]
            vec = encode_query(e5, q, config)
            ve = unit_ids(vector_search(client, config, vec, args.depth))
            bm = unit_ids(bm25_search(client, config, q, args.depth))
            # Profundo: solo para ver dónde quedó lo esperado. Top-20 real: parámetros de LB-1.
            hy = unit_ids(hybrid_search(client, config, vec, q, args.depth, args.depth, LB.rrf_k))
            lb1 = unit_ids(hybrid_search(client, config, vec, q, LB.prefetch_k, LB.candidate_k, LB.rrf_k))
            top_docs = [u.split("-", 1)[0] for u in list(dict.fromkeys(u for u in lb1 if u))[:5]]
            q_words = content_words(q)
            for src in item["sources"]:
                expected = set(src["units"])
                if not expected:
                    continue
                doc = src["document_id"]
                info = catalog.document(doc)
                units = [index.unit(u) for u in src["units"] if index.unit(u)]
                text = "\n".join(u.text for u in units)
                u_words = content_words(text)
                shared = sorted(q_words & u_words)
                name_words = content_words(info.name) if info else set()
                code = (info.code if info else "").lower()
                q_fold = fold(q)
                arts = re.findall(r"\d+", src["spec"] or "")
                rows.append({
                    "id": item["id"], "estrato": item["estrato"], "tipo": item["tipo_jerarquia"], "pregunta": q,
                    "fuente": src["n"], "document_id": doc, "norma": info.name if info else "", "sigla": info.code if info else "",
                    "spec": src["spec"], "units": src["units"], "mapeo": src["mapping"],
                    "n_fragmentos": sum(len(u.chunk_ids) for u in units),
                    "tokens_articulo": sum(len(u.text) for u in units) // 4,
                    "rank_vector": first_rank(ve, expected), "rank_bm25": first_rank(bm, expected),
                    "rank_hibrido": first_rank(hy, expected),
                    "rank_lb1": first_rank(lb1, expected),
                    "en_top20": first_rank(lb1, expected) is not None,
                    "palabras_compartidas": shared, "n_compartidas": len(shared),
                    "cobertura_pregunta": round(len(shared) / len(q_words), 2) if q_words else 0,
                    "pregunta_nombra_norma": bool(code and re.search(rf"\b{re.escape(code)}\b", q_fold))
                                             or (len(name_words & q_words) >= max(2, len(name_words) // 2)),
                    "pregunta_nombra_articulo": any(re.search(rf"\b{a}\b", q) for a in arts),
                    "articulo_nombra_su_norma": bool(code and re.search(rf"\b{re.escape(code)}\b", fold(text)))
                                                or len(name_words & u_words) >= max(2, int(len(name_words) * 0.6)),
                    "top5_documentos": top_docs,
                    "extracto": re.sub(r"\s+", " ", text)[:600],
                })
    finally:
        client.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "diagnostico.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    missed = [r for r in rows if not r["en_top20"]]
    found = [r for r in rows if r["en_top20"]]
    mean = lambda xs: sum(xs) / len(xs) if xs else 0  # noqa: E731
    fmt = lambda r: "—" if r is None else str(r)  # noqa: E731
    lines = [f"# Diagnóstico de fuentes fuera de los {LB.candidate_k} candidatos",
             "",
             f"Fuentes evaluadas: {len(rows)}; fuera del Top-{LB.candidate_k} híbrido: {len(missed)} "
             f"({len(missed) / len(rows):.0%}). Profundidad de búsqueda: {args.depth}.",
             "",
             "| Grupo | N | Cobertura de la pregunta (prom.) | Pregunta nombra la norma | Artículo nombra su norma |",
             "|---|---|---|---|---|"]
    for name, grp in (("En Top-20", found), ("Fuera del Top-20", missed)):
        lines.append(f"| {name} | {len(grp)} | {mean([r['cobertura_pregunta'] for r in grp]):.2f} | "
                     f"{sum(r['pregunta_nombra_norma'] for r in grp)} | {sum(r['articulo_nombra_su_norma'] for r in grp)} |")
    lines += ["", "Documentos que ocupan el Top-5 en los casos perdidos: " +
              ", ".join(f"{d} ({n})" for d, n in Counter(d for r in missed for d in r["top5_documentos"]).most_common(10)),
              "", "## Casos", ""]
    for r in sorted(missed, key=lambda r: (r["estrato"], r["id"])):
        lines += [f"### {r['id']} · F{r['fuente']} · {r['estrato']} {r['tipo']}",
                  f"- **Pregunta:** {r['pregunta']}",
                  f"- **Esperado:** {r['document_id']} ({r['sigla']} · {r['norma']}) · {r['spec']} → {', '.join(r['units'])} "
                  f"[{r['mapeo']}; {r['n_fragmentos']} fragmentos, ~{r['tokens_articulo']} tokens]",
                  f"- **Posición del mejor fragmento (búsqueda a {args.depth}):** vectorial {fmt(r['rank_vector'])} · "
                  f"BM25 {fmt(r['rank_bm25'])} · híbrido {fmt(r['rank_hibrido'])}",
                  f"- **Vocabulario compartido** ({r['n_compartidas']}; {r['cobertura_pregunta']:.0%} de la pregunta): "
                  f"{', '.join(r['palabras_compartidas']) or '—'}",
                  f"- **Pregunta nombra la norma:** {'sí' if r['pregunta_nombra_norma'] else 'no'} · "
                  f"**nombra el artículo:** {'sí' if r['pregunta_nombra_articulo'] else 'no'} · "
                  f"**el artículo nombra su norma:** {'sí' if r['articulo_nombra_su_norma'] else 'no'}",
                  f"- **En su lugar (Top-5):** {', '.join(r['top5_documentos'])}",
                  f"- **Extracto:** {r['extracto']}", ""]
    (args.out_dir / "diagnostico.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"Casos: {len(missed)} → {args.out_dir / 'diagnostico.md'}")


if __name__ == "__main__":
    main()
