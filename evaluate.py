#!/usr/bin/env python3
"""
Evalúa el asistente INVEST contra un conjunto de historias etiquetadas por expertos.

Cada fila del CSV debe tener: id, story, acceptance_criteria, context, I, N, V, E, S, T
(1 = el criterio se cumple, 0 = no se cumple).

Ejemplos:
    python evaluate.py --data datos/historias_demo.csv --provider heuristic
    python evaluate.py --data datos/historias_demo.csv --strategies zero_shot few_shot cot --repeats 3

Métricas (clase positiva = DEFECTO, es decir, criterio NO cumplido):
    precisión, recall, F1, exactitud y kappa de Cohen por criterio; macro-F1; coincidencia exacta de las 6
    dimensiones; y, con --repeats > 1, la estabilidad entre ejecuciones (acuerdo entre corridas).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
import time

from invest_assistant import (CRITERIA, STRATEGIES, NOMBRES, evaluate_story, make_backend)


def load_gold(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["gold"] = {k: int(r[k]) for k in CRITERIA}
    return rows


def confusion(gold: list[int], pred: list[int]) -> dict:
    # positivo = defecto (valor 0)
    tp = sum(g == 0 and p == 0 for g, p in zip(gold, pred))
    fp = sum(g == 1 and p == 0 for g, p in zip(gold, pred))
    fn = sum(g == 0 and p == 1 for g, p in zip(gold, pred))
    tn = sum(g == 1 and p == 1 for g, p in zip(gold, pred))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn)


def metrics(gold: list[int], pred: list[int]) -> dict:
    c = confusion(gold, pred)
    n = len(gold)
    prec = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
    rec = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (c["tp"] + c["tn"]) / n if n else 0.0
    pe = ((c["tp"] + c["fp"]) * (c["tp"] + c["fn"]) + (c["tn"] + c["fn"]) * (c["tn"] + c["fp"])) / (n * n) if n else 0
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 1.0
    return dict(precision=prec, recall=rec, f1=f1, accuracy=acc, kappa=kappa, **c)


def run_strategy(rows, backend, strategy, repeats, delay_s: float = 2.0):
    """Devuelve una lista de corridas; cada corrida es {id: resultado}."""
    corridas = []
    for rep in range(repeats):
        res = {}
        for idx, r in enumerate(rows):
            res[r["id"]] = evaluate_story(r["story"], backend, strategy, r["acceptance_criteria"], r.get("context", ""))
            if delay_s > 0 and idx < len(rows) - 1:
                time.sleep(delay_s)
        corridas.append(res)
        print(f"  corrida {rep + 1}/{repeats} completada")
    return corridas


def stability(corridas, rows) -> float | None:
    """% de decisiones (historia × criterio) idénticas entre pares de corridas."""
    if len(corridas) < 2:
        return None
    iguales = total = 0
    for a, b in itertools.combinations(corridas, 2):
        for r in rows:
            ra, rb = a[r["id"]], b[r["id"]]
            if ra["error"] or rb["error"]:
                continue
            for k in CRITERIA:
                iguales += ra["criterios"][k]["cumple"] == rb["criterios"][k]["cumple"]
                total += 1
    return iguales / total if total else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datos/historias_demo.csv")
    ap.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=["zero_shot", "few_shot", "cot"])
    ap.add_argument("--provider", choices=["openai", "gemini", "heuristic"], default="openai")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=1, help="Corridas por estrategia (para medir estabilidad)")
    ap.add_argument("--delay", type=float, default=2.0, help="Segundos de pausa entre historias")
    ap.add_argument("--outdir", default="resultados")
    args = ap.parse_args(argv)

    rows = load_gold(args.data)
    backend = make_backend(args.provider, args.model, args.temperature, args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    estrategias = ["(reglas)"] if args.provider == "heuristic" else args.strategies
    resumen, por_criterio = [], []

    for strat in estrategias:
        print(f"Estrategia: {strat}")
        delay = 0.0 if args.provider == "heuristic" else args.delay
        corridas = run_strategy(rows, backend, "zero_shot" if strat == "(reglas)" else strat, args.repeats, delay_s=delay)
        primera = corridas[0]
        validas = [r for r in rows if not primera[r["id"]]["error"]]
        errores = len(rows) - len(validas)
        # Predicciones de la primera corrida (para métricas principales)
        macro, exactas = [], 0
        for k in CRITERIA:
            g = [r["gold"][k] for r in validas]
            p = [int(primera[r["id"]]["criterios"][k]["cumple"]) for r in validas]
            m = metrics(g, p)
            macro.append(m["f1"])
            por_criterio.append({"estrategia": strat, "criterio": f"{k} ({NOMBRES[k]})", **m})
        for r in validas:
            exactas += all(int(primera[r["id"]]["criterios"][k]["cumple"]) == r["gold"][k] for k in CRITERIA)
        toks_in = sum(primera[r["id"]]["tokens"]["prompt_tokens"] for r in rows)
        toks_out = sum(primera[r["id"]]["tokens"]["completion_tokens"] for r in rows)
        lat = sum(primera[r["id"]]["latencia_s"] for r in rows) / len(rows)
        estab = stability(corridas, validas)
        resumen.append({
            "estrategia": strat, "historias": len(rows), "errores_formato": errores,
            "macro_F1": sum(macro) / len(macro),
            "coincidencia_exacta": exactas / len(validas) if validas else 0.0,
            "estabilidad": estab if estab is not None else "",
            "tokens_entrada": toks_in, "tokens_salida": toks_out, "latencia_media_s": round(lat, 2),
        })
        # Predicciones detalladas
        with open(os.path.join(args.outdir, f"predicciones_{strat.strip('()')}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", *[f"{k}_gold" for k in CRITERIA], *[f"{k}_pred" for k in CRITERIA],
                        *[f"{k}_puntaje" for k in CRITERIA], "puntaje_global", "error"])
            for r in rows:
                x = primera[r["id"]]
                c = x["criterios"]
                w.writerow([r["id"], *[r["gold"][k] for k in CRITERIA],
                            *[int(c[k]["cumple"]) if c else "" for k in CRITERIA],
                            *[c[k]["puntaje"] if c else "" for k in CRITERIA], x["puntaje_global"], x["error"]])

    def dump(path, lista):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(lista[0].keys()))
            w.writeheader()
            w.writerows(lista)

    dump(os.path.join(args.outdir, "metricas_resumen.csv"), resumen)
    dump(os.path.join(args.outdir, "metricas_por_criterio.csv"), por_criterio)

    md = ["| Estrategia | Macro-F1 | Coincidencia exacta | Estabilidad | Errores de formato |", "|---|---|---|---|---|"]
    for s in resumen:
        est = f"{s['estabilidad']:.2f}" if s["estabilidad"] != "" else "—"
        md.append(f"| {s['estrategia']} | {s['macro_F1']:.2f} | {s['coincidencia_exacta']:.2f} | {est} | {s['errores_formato']} |")
    md += ["", "| Estrategia | Criterio | Precisión | Recall | F1 | Kappa |", "|---|---|---|---|---|---|"]
    for r in por_criterio:
        md.append(f"| {r['estrategia']} | {r['criterio']} | {r['precision']:.2f} | {r['recall']:.2f} | {r['f1']:.2f} | {r['kappa']:.2f} |")
    with open(os.path.join(args.outdir, "tablas.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n" + "\n".join(md[:2 + len(resumen)]))
    print(f"\nArchivos escritos en {args.outdir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())