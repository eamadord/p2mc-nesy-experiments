"""
Benchmark de coste por bloques intercalados (tiempo, tokens y VRAM) entre brazos del experimento 4.

Por qué: los tiempos de ejecuciones separadas no son comparables (la carga de la GPU cambia entre ejecuciones; en los
experimentos 1-3 el mismo `llm` tardó 3,8 s y 4,7 s). Aquí todos los brazos procesan LOS MISMOS papers en el MISMO proceso,
en bloques: para cada bloque de B papers se ejecuta cada brazo (orden aleatorio por bloque). Así la deriva de carga
afecta a todos por igual y la carga/descarga de modelos se amortiza en B papers en lugar de repetirse en cada paper.
El tiempo se informa con y sin carga de modelo (llm_load_s).

Brazos (--arms), formato  etiqueta=generación:ruta[:política]:
  A0=gen2024orig:llm        P2MC original (reproducción de entradas)
  A2=gen2026:llm            modelo grande actual
  A3=gen2026:small          modelo pequeño
  A4=gen2026:cbr:cat        small + caso solo en la categoría (el caso sale de --cases-from)

Uso:
  python scripts/bench_timing.py --dataset kge --arms A0=gen2024orig:llm A2=gen2026:llm A3=gen2026:small A4=gen2026:cbr:cat \\
         --cases-from gen2024orig --n 60 --block 10
  python scripts/bench_timing.py --dataset kge --mock ...          # prueba sin GPU
Salida: results/<perfil>/timing_interleaved.csv (por paper y brazo) y timing_interleaved_summary.csv.
"""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from model_card_generation_pipeline import FieldPipeline  # noqa: E402
from utils.case_base import CaseBase, Embedder  # noqa: E402


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def gpu_mem_mib():
    """Memoria de GPU usada (MiB) según nvidia-smi; NaN si no está disponible."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return float(max(float(x) for x in out))
    except Exception:
        return float("nan")


def parse_arm(spec):
    label, rest = spec.split("=", 1)
    parts = rest.split(":")
    gen, route = parts[0], parts[1]
    policy = parts[2] if len(parts) > 2 else None
    return {"label": label, "generation": gen, "route": route, "policy": policy}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="kge", choices=sorted(config.DATASETS))
    ap.add_argument("--arms", nargs="+", required=True, metavar="ETIQUETA=GEN:RUTA[:POLITICA]")
    ap.add_argument("--cases-from", default=None, choices=sorted(config.GENERATIONS),
                    help="generación cuyas predicciones llm se usan como casos en los brazos cbr")
    ap.add_argument("--n", type=int, default=60, help="papers de test a cronometrar")
    ap.add_argument("--block", type=int, default=10, help="papers por bloque")
    ap.add_argument("--threshold", type=int, default=None, help="tamaño de la base de casos (por defecto el mayor del perfil)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embedder", choices=["minilm", "tfidf"], default=None, help="embedder (por defecto el del perfil)")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    EXP = config.dataset_profile(args.dataset)
    if args.embedder:
        EXP["embedder"] = args.embedder
    out = Path(EXP["out_dir"] + ("_mock" if args.mock else "")) / EXP["name"]
    corpus = {p["arxiv_id"]: p for p in read_jsonl(out / "cache" / "corpus.jsonl")}
    split = json.loads((out / "split.json").read_text())
    z = np.load(out / "cache" / f"embeddings_{EXP['embedder']}.npz")
    emb = {i: e for i, e in zip(z["ids"].tolist(), z["emb"])}
    arms = [parse_arm(a) for a in args.arms]

    client = None
    if args.mock:
        from extractors.field_extractor import MockOllamaClient
        client = MockOllamaClient()
    pipes = {g: FieldPipeline(generation=g, client=client, profile=EXP) for g in {a["generation"] for a in arms}}
    policies = EXP.get("case_policies") or {}

    # base de casos (solo si hay brazos cbr)
    retrieve = None
    if any(a["route"] == "cbr" for a in arms):
        if not args.cases_from:
            raise SystemExit("Hay brazos cbr: indica --cases-from")
        import experiment_cbr as E
        E.EXP, E.OUT, E.CACHE = EXP, out, out / "cache"
        preds = {r["arxiv_id"]: r for r in read_jsonl(out / args.cases_from / "predictions" / "llm.jsonl")}
        pool = [p for p in split["pool"] if p in preds]
        random.Random(args.seed).shuffle(pool)
        thr = args.threshold or max(EXP["thresholds"])
        chosen = pool[:thr]
        cb = CaseBase(Embedder(EXP["embedder"]))
        cb.add_many([E._case_from_prediction(preds[p], corpus) for p in chosen],
                    embeddings=np.stack([emb[p] for p in chosen]))
        print(f"[bench] base de casos: {len(chosen)} casos de {args.cases_from}")
        retrieve = lambda pid: cb.retrieve(k=EXP["k"], exclude_id=pid, query_embedding=emb[pid])  # noqa: E731

    ids = list(split["test"])
    random.Random(args.seed).shuffle(ids)
    ids = ids[: args.n]
    # calentamiento: un paper por brazo, sin medir (carga los modelos)
    for a in arms:
        _run(pipes[a["generation"]], a, corpus[ids[0]], retrieve, policies, ids[0])
    rows, rng = [], random.Random(args.seed + 1)
    for b in range(0, len(ids), args.block):
        block = ids[b:b + args.block]
        order = arms[:]
        rng.shuffle(order)
        for a in order:
            for pid in block:
                t0 = time.perf_counter()
                _, usage, _ = _run(pipes[a["generation"]], a, corpus[pid], retrieve, policies, pid)
                wall = time.perf_counter() - t0
                rows.append({"arm": a["label"], "arxiv_id": pid, "block": b // args.block, "wall_s": wall,
                             **{k: usage.get(k) for k in ("llm_compute_s", "llm_load_s", "prompt_tokens", "gen_tokens", "llm_calls")},
                             "gpu_mem_mib": gpu_mem_mib()})
        print(f"[bench] bloque {b // args.block + 1}/{(len(ids) + args.block - 1) // args.block}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "timing_interleaved.csv", index=False)
    g = df.groupby("arm").agg(papers=("arxiv_id", "nunique"), wall_s=("wall_s", "mean"), llm_compute_s=("llm_compute_s", "mean"),
                              llm_load_s=("llm_load_s", "mean"), prompt_tokens=("prompt_tokens", "mean"),
                              gen_tokens=("gen_tokens", "mean"), gpu_mem_mib_max=("gpu_mem_mib", "max"))
    ref = args.arms[0].split("=")[0]
    g["wall_vs_" + ref] = g["wall_s"] / g.loc[ref, "wall_s"]
    g["wall_without_load_s"] = g["wall_s"] - g["llm_load_s"].fillna(0)
    g = g.loc[[a["label"] for a in arms]]
    g.to_csv(out / "timing_interleaved_summary.csv")
    print(g.round(3).to_string())


def _run(pipe, arm, paper, retrieve, policies, pid):
    cases = None
    use = None
    if arm["route"] == "cbr":
        cases = [c for _, c in retrieve(pid)]
        use = policies[arm["policy"]] if arm["policy"] else None
    return pipe.run(arm["route"], paper, cases, use_case_for=use)


if __name__ == "__main__":
    main()
