"""
Herramientas de evaluación de P2MC-NeSy.

Cambios respecto a la versión anterior:
  * La evaluación principal es EXACT MATCH sobre entidades normalizadas
    (conjuntos -> P/R/F1). BERTScore sin reescalar devolvía ~0.8 incluso
    para cadenas sin relación y no discriminaba.
  * Normalizadores específicos por campo: métricas, datasets, URLs de
    repositorios, tareas, nombres de modelo y categorías.
  * BERTScore queda como métrica OPCIONAL solo para el nombre del modelo,
    con rescale_with_baseline=True y carga perezosa (antes se cargaba
    roberta-large en GPU solo con importar el módulo).
  * Se conservan clean_raw_llm_entity, normalize_entity,
    calculate_exact_match_f1 y aplanar por compatibilidad.
"""
import math
import re
import unicodedata

from utils.category_mapper import canonical_category

# ---------------------------------------------------------------------------
# Alias de métricas (claves ya normalizadas: minúsculas, sin espacios ni guiones)
# ---------------------------------------------------------------------------
ALIAS_MAP = {
    "mrr": "mrr",
    "meanreciprocalrank": "mrr",
    "meanreciprocalranking": "mrr",
    "mr": "mr",
    "meanrank": "mr",
    "f1": "f1",
    "f1score": "f1",
    "f1measure": "f1",
    "fscore": "f1",
    "accuracy": "accuracy",
    "acc": "accuracy",
    "auc": "auroc",
    "auroc": "auroc",
    "rocauc": "auroc",
    "aucroc": "auroc",
    "areaundertheroccurve": "auroc",
    "auprc": "auprc",
    "aupr": "auprc",
    "prauc": "auprc",
    "aucpr": "auprc",
    "ap": "ap",
    "averageprecision": "ap",
    "map": "map",
    "meanap": "map",
    "meanaverageprecision": "map",
    "precision": "precision",
    "recall": "recall",
}

# Palabras de "configuración" que no cambian la métrica en sí.
_METRIC_NOISE_WORDS = r"\b(filtered|filter|filt|raw|test|valid|validation|ext)\b"


def aplanar(l):
    flat = []
    for i in l:
        if isinstance(i, (list, tuple)):
            flat.extend(aplanar(i))
        else:
            flat.append(str(i))
    return flat


def _strip_accents(s):
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))


# ---------------------------------------------------------------------------
# Limpieza bruta de salidas de LLM
# ---------------------------------------------------------------------------
def clean_raw_llm_entity(value):
    """Elimina citas, LaTeX y números sueltos de una entidad devuelta por un LLM."""
    if value is None:
        return ""
    s = str(value).strip()
    s = re.sub(r"\[[^\]]{1,50}\]", "", s)
    s = re.sub(r"\((?:[^\)]*\d{4}[^\)]*|[^\)]*et\s*al\.?[^\)]*)\)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\$([^$]+?)\$", r"\1", s)
    s = re.sub(r"\\(?:textbf|textit|text|mathbf|mathrm|mathit)\{([^{}]*)\}", r"\1", s)
    for _ in range(3):
        s = re.sub(r"[_^]\{([^{}]*)\}", r"\1", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s).strip(" .,:;-")
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?%?", s):
        return ""
    return s if len(s) >= 2 else ""


# ---------------------------------------------------------------------------
# Normalizadores por campo
# ---------------------------------------------------------------------------
def _compact(s):
    return re.sub(r"[-\s_/,.:;'\"]+", "", s)


def normalize_metric(entity):
    if not entity:
        return ""
    s = _strip_accents(str(entity).lower().strip())
    s = s.replace("%", "")
    s = re.sub(_METRIC_NOISE_WORDS, " ", s)

    # "Mean Reciprocal Rank (MRR)" -> probamos fuera y dentro del paréntesis
    inside = re.findall(r"\(([^)]*)\)", s)
    outside = re.sub(r"\([^)]*\)", " ", s)
    candidates = [outside] + inside + [s.replace("(", " ").replace(")", " ")]

    def _norm_one(x):
        x = _compact(x)
        x = x.replace("hitsat", "hits@").replace("hitat", "hits@")
        m = re.fullmatch(r"(?:hits?|h|hr|hitratio)@?(\d+)", x)
        if m:
            return f"hits@{m.group(1)}"
        m = re.fullmatch(r"(ndcg|map|mrr|p|precision|recall)@(\d+)", x)
        if m:
            return f"{m.group(1)}@{m.group(2)}"
        return ALIAS_MAP.get(x, x)

    normed = [_norm_one(c) for c in candidates if _compact(c)]
    if not normed:
        return ""
    known = set(ALIAS_MAP.values())
    for n in normed:
        if n in known or re.match(r"^(hits|ndcg|map|mrr|p|precision|recall)@\d+$", n):
            return n
    return normed[0]


def normalize_dataset(entity):
    if not entity:
        return ""
    s = _strip_accents(str(entity).lower().strip())
    s = re.sub(r"\s*\(.*?\)\s*", " ", s)  # "wn18 (filtered)" -> "wn18"
    return _compact(s)


def normalize_entity(entity, is_metric=False):
    """Compatibilidad con la API anterior."""
    return normalize_metric(entity) if is_metric else normalize_dataset(entity)


def normalize_url(url):
    """
    https://github.com/Owner/Repo/tree/main -> github.com/owner/repo
    Para hosts de código conservamos host/owner/repo; para el resto,
    host + ruta sin barra final.
    """
    if not url:
        return ""
    s = str(url).strip().lower()
    s = s.strip("<>()[]{}\"' .,;")
    s = re.sub(r"^[a-z]+://", "", s)
    s = re.sub(r"^www\.", "", s)
    s = s.split("#")[0].split("?")[0]
    s = re.sub(r"\.git$", "", s).rstrip("/")
    m = re.match(r"^(github\.com|gitlab\.com|bitbucket\.org)/([^/\s]+)/([^/\s]+)", s)
    if m:
        repo = re.sub(r"\.git$", "", m.group(3))
        return f"{m.group(1)}/{m.group(2)}/{repo}"
    return s


def _singular(tok):
    """Singular inglés sencillo, solo para comparar: embeddings = embedding, queries = query."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith(("sses", "xes", "ches", "shes", "zes")):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is", "as")):
        return tok[:-1]
    return tok


def normalize_task(task):
    """
    Normalización de una tarea ABIERTA para compararla con el ground truth: sin acentos, minúsculas,
    sin puntuación ni guiones y en singular. Es lo único que se hace: no hay vocabulario ni
    coincidencias aproximadas. "Link Prediction" = "link prediction"; "Knowledge Graph Embeddings" =
    "knowledge graph embedding".
    """
    if not task:
        return ""
    s = _strip_accents(str(task).lower().strip())
    return " ".join(_singular(t) for t in re.sub(r"[^a-z0-9]+", " ", s).split())


# Palabras que no distinguen una tarea de otra al medir el solapamiento.
_TASK_STOPWORDS = {"a", "an", "the", "of", "for", "in", "on", "and", "with", "to", "using", "via", "by", "from", "at", "as"}

# Umbral de solapamiento (Dice) para dar dos tareas por la misma. Elegido tras revisar pares reales con
# scripts/tasks_threshold_report.py: de 0,6 a 0,7 los pares son coherentes y por debajo de 0,6 al menos la
# mitad no tienen relación. El Dice toma valores discretos (…, 0,50, 0,57, 0,67, 0,75, 0,80, …), así que
# cualquier umbral entre 0,58 y 0,67 da el mismo resultado. Ningún umbral único separa bien todos los pares:
# conviene declararlo en el paper junto a la sensibilidad del F1 al umbral.
DEFAULT_TASK_THRESHOLD = 0.6


def task_tokens(task):
    return {t for t in normalize_task(task).split() if t not in _TASK_STOPWORDS}


def _digit_tokens(tokens):
    return {t for t in tokens if any(ch.isdigit() for ch in t)}


def entity_similarity(a, b, strict_numbers=False):
    """
    Solapamiento entre dos entidades abiertas (tarea, área, dataset, métrica): coeficiente de Dice sobre sus
    palabras normalizadas (2·|A∩B| / (|A|+|B|)), de 0 a 1. Es 1 si tienen las mismas palabras, y 0,86 entre
    "knowledge graph completion task" y "knowledge graph completion".
    strict_numbers=True: si una tiene un token con cifras que la otra no tiene, la similitud es 0. Sirve para
    datasets y métricas, donde la cifra distingue entidades ("FB15k-237" != "FB15k", "Hits@10" != "Hits@1").
    """
    ta, tb = task_tokens(a), task_tokens(b)
    if not ta or not tb:
        return 1.0 if normalize_task(a) and normalize_task(a) == normalize_task(b) else 0.0
    if strict_numbers and _digit_tokens(ta) != _digit_tokens(tb):
        return 0.0
    return 2 * len(ta & tb) / (len(ta) + len(tb))


def task_similarity(a, b):
    """Solapamiento entre dos tareas abiertas (ver entity_similarity)."""
    return entity_similarity(a, b)


def soft_prf(predictions, ground_truth, threshold=DEFAULT_TASK_THRESHOLD, strict_numbers=False):
    """
    P/R/F1 de entidades abiertas con coincidencia por SOLAPAMIENTO: dos tareas coinciden si su Dice >= threshold, y cada
    tarea se empareja como máximo con otra (se asignan primero los pares más parecidos).
    Devuelve (nan, nan, nan) si el ground truth no tiene tareas.
    """
    def unique(items):
        out, seen = [], set()
        for t in items or []:
            n = normalize_task(t)
            if n and n not in seen:
                seen.add(n)
                out.append(t)
        return out
    P, G = unique(predictions), unique(ground_truth)
    if not G:
        return math.nan, math.nan, math.nan
    if not P:
        return 0.0, 0.0, 0.0
    cands = sorted(((entity_similarity(p, g, strict_numbers), i, j) for i, p in enumerate(P) for j, g in enumerate(G)),
                   reverse=True)
    used_p, used_g, tp = set(), set(), 0
    for sim, i, j in cands:
        if sim + 1e-9 < threshold:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); tp += 1
    p, r = tp / len(P), tp / len(G)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def open_tasks(fields):
    """Tareas predichas ABIERTAS de una predicción: tasks_raw (salida del modelo) o, si no la hay, tasks."""
    return fields.get("tasks_raw") or fields.get("tasks") or []


def normalize_name(name):
    if not name:
        return ""
    s = _strip_accents(str(name).lower().strip())
    s = re.sub(r"\s*\(.*?\)\s*", " ", s)  # "TransC (bern)" -> "transc"
    s = re.sub(r"\b(model|framework|method|approach|the)\b", " ", s)
    return re.sub(r"[^a-z0-9]+", "", s)


def _name_tokens(name):
    s = _strip_accents(str(name).lower())
    s = re.sub(r"\(.*?\)", " ", s)
    stop = {"model", "the", "a", "an", "of", "for"}
    return [t for t in re.split(r"[^a-z0-9]+", s) if t and t not in stop]


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def set_prf(predictions, ground_truth, normalizer):
    """
    P/R/F1 sobre conjuntos normalizados.
    Devuelve (nan, nan, nan) si el ground truth está vacío (campo no evaluable).
    """
    gt = {normalizer(g) for g in (ground_truth or []) if normalizer(g)}
    if not gt:
        return math.nan, math.nan, math.nan
    pred = {normalizer(p) for p in (predictions or []) if normalizer(p)}
    if not pred:
        return 0.0, 0.0, 0.0
    tp = len(pred & gt)
    p = tp / len(pred)
    r = tp / len(gt)
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def calculate_exact_match_f1(predictions, ground_truth, is_metric=False):
    """Compatibilidad con la API anterior (ambos vacíos -> 1.0)."""
    if not predictions and not ground_truth:
        return 1.0, 1.0, 1.0
    p, r, f = set_prf(predictions, ground_truth, lambda x: normalize_entity(x, is_metric))
    if math.isnan(f):
        return 0.0, 0.0, 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def name_scores(prediction, ground_truth):
    """
    exact:    coincidencia exacta normalizada (0/1)
    relaxed:  una cadena normalizada contiene a la otra ('ConvE' vs 'ConvE model')
    token_f1: F1 a nivel de token (estilo SQuAD)
    """
    gts = ground_truth if isinstance(ground_truth, list) else [ground_truth]
    gts = [g for g in gts if g and normalize_name(g)]
    if not gts:
        return {"exact": math.nan, "relaxed": math.nan, "token_f1": math.nan}
    pred = prediction[0] if isinstance(prediction, list) and prediction else prediction
    pn = normalize_name(pred) if pred else ""
    if not pn:
        return {"exact": 0.0, "relaxed": 0.0, "token_f1": 0.0}

    best = {"exact": 0.0, "relaxed": 0.0, "token_f1": 0.0}
    for g in gts:
        gn = normalize_name(g)
        exact = float(pn == gn)
        relaxed = float(bool(exact) or (len(pn) >= 3 and len(gn) >= 3 and (pn in gn or gn in pn)))
        pt, gt_ = _name_tokens(pred), _name_tokens(g)
        common = sum(min(pt.count(t), gt_.count(t)) for t in set(pt))
        if common == 0 or not pt or not gt_:
            tf1 = 0.0
        else:
            tp_, tr_ = common / len(pt), common / len(gt_)
            tf1 = 2 * tp_ * tr_ / (tp_ + tr_)
        for k, v in (("exact", exact), ("relaxed", relaxed), ("token_f1", tf1)):
            best[k] = max(best[k], v)
    return best


def category_accuracy(prediction, ground_truth, labelset=None):
    """Accuracy del campo cerrado. Sin labelset se usa la taxonomía KGE."""
    canon = labelset.canonical if labelset is not None else canonical_category
    gt = canon(ground_truth)
    if gt is None:
        return math.nan
    return float(canon(prediction) == gt)


def open_category_match(prediction, ground_truth, threshold=DEFAULT_TASK_THRESHOLD):
    """
    Área/categoría ABIERTA: acierta si la predicción (texto libre) solapa con la del ground truth (Dice >=
    threshold tras normalizar). "Graphs" = "graph"; "Natural Language Processing" ~ "Natural Language
    Processing (NLP)". NaN si el ground truth no tiene valor.
    """
    gts = ground_truth if isinstance(ground_truth, list) else [ground_truth]
    gts = [g for g in gts if g and normalize_task(g)]
    if not gts:
        return math.nan
    pred = prediction[0] if isinstance(prediction, list) and prediction else prediction
    if not pred or not normalize_task(pred):
        return 0.0
    return float(any(entity_similarity(pred, g) + 1e-9 >= threshold for g in gts))


# ---------------------------------------------------------------------------
# Diagnóstico de copia (CBR): ¿la predicción es idéntica al valor del caso recuperado?
# ---------------------------------------------------------------------------
def same_as_case(field, pred_fields, case_fields):
    """
    1.0 si la predicción de `field` es IDÉNTICA (tras normalizar) al valor del caso, 0.0 si no, NaN si el caso no
    tiene valor para ese campo (no hay nada que copiar). Los campos de lista se comparan como conjuntos.
    """
    if field == "tasks":
        p, c = open_tasks(pred_fields), open_tasks(case_fields)
    else:
        p, c = pred_fields.get(field), case_fields.get(field)
    norm = {"name": normalize_name, "repo": normalize_url}.get(field, normalize_task)
    as_set = lambda v: {norm(x) for x in ([v] if isinstance(v, str) else (v or [])) if norm(x)}
    cs = as_set(c)
    if not cs:
        return math.nan
    return float(as_set(p) == cs)


# ---------------------------------------------------------------------------
# BERTScore opcional (solo nombre del modelo)
# ---------------------------------------------------------------------------
_bert_scorer = None


def bertscore_name(prediction, ground_truth):
    """BERTScore F1 reescalado con la línea base. Carga perezosa del modelo."""
    global _bert_scorer
    if not ground_truth:
        return math.nan
    if not prediction:
        return 0.0
    if _bert_scorer is None:
        import torch
        from bert_score import BERTScorer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _bert_scorer = BERTScorer(lang="en", rescale_with_baseline=True, device=device)
    pred = prediction[0] if isinstance(prediction, list) else prediction
    gt = ground_truth[0] if isinstance(ground_truth, list) else ground_truth
    _, _, f1 = _bert_scorer.score([str(pred)], [str(gt)], verbose=False)
    return float(f1.item())


# ---------------------------------------------------------------------------
# Puntuación de un paper completo
# ---------------------------------------------------------------------------
FIELDS = ["name", "category", "tasks", "repo", "datasets", "metrics"]

# Métrica principal por campo (la que se usa en tablas y tests pareados).
PRIMARY_METRIC = {
    "name": "name_relaxed",
    "category": "category_acc",
    "tasks": "tasks_f1",
    "tasks_exact": "tasks_exact_f1",
    "repo": "repo_f1",
    "datasets": "datasets_f1",
    "metrics": "metrics_f1",
}


def score_paper(pred, gt, labelset=None, task_threshold=DEFAULT_TASK_THRESHOLD, extra_task_thresholds=(),
                open_mode=False):
    """
    pred: dict con name (str), category (str), tasks, repo, datasets, metrics (listas)
    gt:   dict con las mismas claves (ground truth)
    labelset:   vocabulario del campo cerrado (category_mapper.LabelSet); None = taxonomía KGE.
    open_mode:  True = TODOS los campos son predicciones abiertas (perfil hetero): categoría/área, tareas,
                datasets y métricas se comparan tras normalizar y por solapamiento (>= task_threshold), sin
                alias ni vocabularios. Las comparaciones con alias o exactas se guardan como columnas
                secundarias (*_alias_f1, *_exact_f1, category_exact). False = comportamiento anterior (kge).
    Devuelve un dict plano {campo_metrica: valor}; NaN = campo no evaluable.
    """
    out = {}
    ns = name_scores(pred.get("name"), gt.get("name"))
    out["name_exact"], out["name_relaxed"], out["name_token_f1"] = ns["exact"], ns["relaxed"], ns["token_f1"]
    if open_mode:
        out["category_acc"] = open_category_match(pred.get("category"), gt.get("category"), task_threshold)
        out["category_exact"] = (math.nan if not normalize_task(gt.get("category") or "")
                                 else float(normalize_task(pred.get("category") or "") == normalize_task(gt["category"])))
    else:
        out["category_acc"] = category_accuracy(pred.get("category"), gt.get("category"), labelset)

    # Tareas ABIERTAS: coincidencia por solapamiento (>= task_threshold) y, como referencia, coincidencia
    # exacta tras normalizar. No hay vocabulario.
    predicted_tasks = open_tasks(pred)
    out["tasks_p"], out["tasks_r"], out["tasks_f1"] = soft_prf(predicted_tasks, gt.get("tasks"), task_threshold)
    out["tasks_exact_p"], out["tasks_exact_r"], out["tasks_exact_f1"] = set_prf(predicted_tasks, gt.get("tasks"), normalize_task)
    for th in extra_task_thresholds:      # F1 con otros umbrales, de la MISMA predicción (análisis de sensibilidad)
        out[f"tasks_f1_t{round(th * 100):03d}"] = soft_prf(predicted_tasks, gt.get("tasks"), th)[2]

    p, r, f = set_prf(pred.get("repo"), gt.get("repo"), normalize_url)
    out["repo_p"], out["repo_r"], out["repo_f1"] = p, r, f

    for field, alias_normalizer in (("datasets", normalize_dataset), ("metrics", normalize_metric)):
        if open_mode:
            out[f"{field}_p"], out[f"{field}_r"], out[f"{field}_f1"] = soft_prf(
                pred.get(field), gt.get(field), task_threshold, strict_numbers=True)
            out[f"{field}_exact_f1"] = set_prf(pred.get(field), gt.get(field), normalize_task)[2]
            out[f"{field}_alias_f1"] = set_prf(pred.get(field), gt.get(field), alias_normalizer)[2]
        else:
            p, r, f = set_prf(pred.get(field), gt.get(field), alias_normalizer)
            out[f"{field}_p"], out[f"{field}_r"], out[f"{field}_f1"] = p, r, f

    return out
