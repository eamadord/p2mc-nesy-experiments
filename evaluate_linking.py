"""
Evaluación del ENLAZADO (tareas y datasets -> URIs de LPWC) sobre las predicciones ya generadas.
No predice nada: toma las cadenas de results/<perfil>/<gen>/predictions/*.jsonl, las enlaza y mide.

No hay ground truth enlazado, así que el GT se enlaza con el MISMO enlazador (los nombres de PwC pasan por el
mismo vocabulario/endpoint). Eso mide si cada ruta acaba en el mismo NODO que la verdad; no mide la precisión
del enlazador, que se estima validando a mano una muestra (--sample).

Métricas por ruta (media por paper; la media entre semillas se hace por paper como en evaluate_predictions):
  <campo>_link_rate   fracción de menciones predichas que se enlazan a LPWC (vocabulario o endpoint)
  <campo>_uri_f1      F1 entre el conjunto de URIs predicho y el del GT (URIs propias incluidas: mismo slug = mismo nodo)
  <campo>_lpwc_f1     igual, pero solo con URIs de LPWC en ambos lados (ignora lo que no existe en LPWC)

Uso (en el servidor; necesita acceso a linkedpaperswithcode.com):
  python evaluate_linking.py --dataset hetero_open --count-only      # cuántas cadenas únicas hay (sin consultar)
  python evaluate_linking.py --dataset hetero_open                   # enlaza y evalúa (caché en results/.../link_cache.json)
  python evaluate_linking.py --dataset hetero_open --offline         # solo vocabulario local (sin endpoint)
  python evaluate_linking.py --dataset hetero_open --sample 100      # CSV para validar a mano 100 enlaces
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

import config
from evaluate_predictions import bootstrap_ci, parse_config
from utils.linker import Linker, is_lpwc

FIELDS = {"tasks": "link_task", "datasets": "link_dataset"}


def f1_sets(pred, gt):
    pred, gt = set(pred), set(gt)
    if not pred and not gt:
        return math.nan
    if not pred or not gt:
        return 0.0
    tp = len(pred & gt)
    p, r = tp / len(pred), tp / len(gt)
    return 0.0 if tp == 0 else 2 * p * r / (p + r)


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_gt_and_files(out):
    split = json.loads((out / "split.json").read_text())
    test = set(split["test"])
    gt = {}
    for p in _jsonl(out / "cache" / "corpus.jsonl"):
        if p["arxiv_id"] in test:
            gt[p["arxiv_id"]] = p["gt"]
    files = []
    for gen_dir in sorted(d for d in out.iterdir() if (d / "predictions").is_dir()):
        for path in sorted((gen_dir / "predictions").glob("*.jsonl")):
            cfg = parse_config(path.stem)
            if cfg is not None:
                files.append((gen_dir.name, cfg, path))
    return gt, files


def unique_mentions(gt, files):
    ms = {f: set() for f in FIELDS}
    for g in gt.values():
        for f in FIELDS:
            ms[f].update(" ".join(str(x).split()) for x in (g.get(f) or []))
    for _, _, path in files:
        for r in _jsonl(path):
            if r["arxiv_id"] in gt:
                for f in FIELDS:
                    ms[f].update(" ".join(str(x).split()) for x in (r["fields"].get(f) or []))
    return {f: {m for m in v if m} for f, v in ms.items()}


def evaluate(out, linker, gt, files):
    gt_uris = {pid: {f: {getattr(linker, FIELDS[f])(m)[0] for m in (g.get(f) or []) if m} for f in FIELDS}
               for pid, g in gt.items()}
    rows = []
    for gen, cfg, path in files:
        for r in _jsonl(path):
            pid = r["arxiv_id"]
            if pid not in gt:
                continue
            row = {"generation": gen, **cfg, "arxiv_id": pid}
            for f, meth in FIELDS.items():
                links = [getattr(linker, meth)(m) for m in (r["fields"].get(f) or []) if m]
                uris = {u for u, _ in links}
                row[f"{f}_link_rate"] = (sum(is_lpwc(u) for u, _ in links) / len(links)) if links else math.nan
                row[f"{f}_uri_f1"] = f1_sets(uris, gt_uris[pid][f])
                row[f"{f}_lpwc_f1"] = f1_sets({u for u in uris if is_lpwc(u)},
                                              {u for u in gt_uris[pid][f] if is_lpwc(u)})
            rows.append(row)
    return pd.DataFrame(rows), gt_uris


def summarize(df):
    cols = [c for c in df.columns if c.endswith(("_link_rate", "_uri_f1", "_lpwc_f1"))]
    out = []
    for (gen, cfg), g in df.groupby(["generation", "config"], sort=False):
        per_paper = g.groupby("arxiv_id")[cols].mean()
        row = {"generation": gen, "config": cfg, "n_papers": per_paper.shape[0]}
        for c in cols:
            v = per_paper[c].dropna()
            row[c] = v.mean() if len(v) else math.nan
            if c.endswith("_uri_f1"):
                row[c + "__ci_lo"], row[c + "__ci_hi"] = bootstrap_ci(v.values)
        out.append(row)
    return pd.DataFrame(out)


def to_markdown(summary, gt_uris, linker_stats):
    cols = [c for c in summary.columns if c.endswith(("_link_rate", "_uri_f1", "_lpwc_f1"))]
    lines = ["# Enlazado a LPWC", "",
             "GT enlazado con el mismo enlazador (no hay GT enlazado independiente). "
             "uri_f1 incluye URIs propias; lpwc_f1 solo URIs existentes en LPWC.", "",
             "| config | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for _, r in summary.iterrows():
        lines.append(f"| {r['config']} | " + " | ".join("" if pd.isna(r[c]) else f"{r[c]:.3f}" for c in cols) + " |")
    n_gt = {f: sum(len(v[f]) for v in gt_uris.values()) for f in FIELDS}
    n_gt_l = {f: sum(is_lpwc(u) for v in gt_uris.values() for u in v[f]) for f in FIELDS}
    lines += ["", "Cobertura del propio GT en LPWC (techo del enlazado): " +
              ", ".join(f"{f} {n_gt_l[f]}/{n_gt[f]}" for f in FIELDS),
              "", f"Resoluciones: {linker_stats}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=config.DEFAULT_DATASET, choices=sorted(config.DATASETS))
    ap.add_argument("--results", default="results")
    ap.add_argument("--offline", action="store_true", help="solo vocabulario local para tareas; datasets con URI propia")
    ap.add_argument("--count-only", action="store_true", help="cuenta cadenas únicas y sale, sin consultar")
    ap.add_argument("--sleep", type=float, default=0.05, help="pausa entre consultas al endpoint (s)")
    ap.add_argument("--sample", type=int, default=0, help="escribe link_sample.csv con N enlaces al azar para validar a mano")
    args = ap.parse_args()

    profile = config.dataset_profile(args.dataset)
    out = Path(args.results) / profile["name"]
    if not (out / "split.json").is_file():
        raise SystemExit(f"No hay resultados en {out}/ (falta split.json).")
    gt, files = load_gt_and_files(out)
    ms = unique_mentions(gt, files)
    print(f"[link] {len(files)} ficheros de predicciones; cadenas únicas: " + ", ".join(f"{f} {len(v)}" for f, v in ms.items()))
    if args.count_only:
        return

    from utils.task_matcher import TaskMatcher
    fetcher = None
    if not args.offline:
        from utils.uri_fetcher import UriFetcher
        fetcher = UriFetcher()
    linker = Linker(fetcher=fetcher, task_matcher=TaskMatcher(profile["tasks_vocab"]),
                    cache_path=out / "link_cache.json", offline=args.offline, sleep=args.sleep)
    # Resolver primero las cadenas únicas (guarda caché por si se interrumpe)
    for f, meth in FIELDS.items():
        for i, m in enumerate(sorted(ms[f]), 1):
            getattr(linker, meth)(m)
            if i % 200 == 0:
                linker.save()
                print(f"[link] {f}: {i}/{len(ms[f])}")
    linker.save()
    if linker.stats["error"]:
        print(f"[link] AVISO: {linker.stats['error']} consultas fallaron (se tratan como URI propia y no se cachean). "
              "Vuelve a ejecutar para reintentarlas antes de dar los números por buenos.")

    df, gt_uris = evaluate(out, linker, gt, files)
    df.to_csv(out / "linking_per_paper.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out / "linking_summary.csv", index=False)
    (out / "linking_summary.md").write_text(to_markdown(summary, gt_uris, linker.stats), encoding="utf-8")
    print((out / "linking_summary.md").read_text(encoding="utf-8"))

    if args.sample:
        rows = [{"field": k.split("::")[0], "mention": k.split("::", 1)[1], "uri": v[0], "source": v[1], "correct": ""}
                for k, v in linker.cache.items() if v[1] in ("vocab", "endpoint")]
        random.Random(0).shuffle(rows)
        pd.DataFrame(rows[:args.sample]).to_csv(out / "link_sample.csv", index=False)
        print(f"[link] muestra para validar a mano: {out / 'link_sample.csv'}")


if __name__ == "__main__":
    main()
