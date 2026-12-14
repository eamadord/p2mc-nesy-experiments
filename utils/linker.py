"""
Enlazado de tareas y datasets a URIs de Linked Papers With Code (LPWC).

Orden de resolución (la primera que acierta gana):
  tareas:   1) vocabulario local (TaskMatcher)  2) endpoint LPWC (ASK sobre /task/<slug>, también sin la palabra final "task")  3) URI propia
  datasets: 1) endpoint LPWC (ASK sobre /dataset/<slug>, probando el nombre tal cual, sin paréntesis y sin palabra genérica final)  2) URI propia

Cada resolución devuelve (uri, source) con source en {"vocab", "endpoint", "own", "error"}:
  "own"   = se consultó y no existe en LPWC -> URI propia (https://w3id.org/p2mc/...)
  "error" = no se pudo consultar el endpoint -> URI propia, NO se cachea (se reintentará la próxima vez)
Solo vocab y endpoint cuentan como "enlazado a LPWC". Las respuestas definitivas se guardan en una caché JSON
para no repetir consultas (muchas rutas repiten las mismas cadenas).
"""
import json
import re
import time
from pathlib import Path

from utils.uri_builder import UriBuilder

LPWC = "https://linkedpaperswithcode.com/"


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def _variants(name, kind):
    """Variantes razonables del nombre antes de consultar: sin paréntesis y sin palabra genérica final."""
    base = re.sub(r"\s*\(.*?\)\s*", " ", name).strip()
    generic = r"\s+(tasks?)$" if kind == "task" else r"\s+(datasets?|benchmarks?|corpus|corpora)$"
    stripped = re.sub(generic, "", base, flags=re.I).strip()
    return [c for c in dict.fromkeys([name, base, stripped]) if slug(c)]


def is_lpwc(uri):
    return str(uri).startswith(LPWC)


class Linker:
    def __init__(self, fetcher=None, task_matcher=None, cache_path=None, offline=False, sleep=0.0):
        self.fetcher = fetcher
        self.task_matcher = task_matcher
        self.offline = offline          # sin endpoint: solo vocabulario local (tareas) / URI propia
        self.sleep = sleep
        self.builder = UriBuilder()
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {}
        self.stats = {"vocab": 0, "endpoint": 0, "own": 0, "error": 0, "cache": 0}
        if self.cache_path and self.cache_path.is_file():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    def save(self):
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache, ensure_ascii=False, indent=0), encoding="utf-8")
            tmp.replace(self.cache_path)

    # ------------------------------------------------------------------ internals
    def _ask(self, method, candidates):
        """Devuelve (uri|None, error:bool). Prueba cada candidato; se detiene en el primero que existe."""
        for cand in candidates:
            try:
                uri = method(cand)
            except Exception:
                return None, True
            if self.sleep:
                time.sleep(self.sleep)
            if uri:
                return uri, False
        return None, False

    def _remember(self, key, uri, source):
        if source != "error":
            self.cache[key] = [uri, source]
        self.stats[source] += 1
        return uri, source

    # ------------------------------------------------------------------ tasks
    def link_task(self, name):
        name = " ".join(str(name or "").split())
        if not name:
            return None, "own"
        key = f"task::{name.lower()}"
        if key in self.cache:
            self.stats["cache"] += 1
            return tuple(self.cache[key])
        if self.task_matcher is not None:
            m = self.task_matcher.match_task(name)
            if m and m.get("uri"):
                return self._remember(key, m["uri"], "vocab")
        own = f"{UriBuilder.BASE_URI}/task/{slug(name)}"
        if self.offline or self.fetcher is None:
            return self._remember(key, own, "own")
        uri, err = self._ask(self.fetcher.guess_task_uri, _variants(name, "task"))
        if uri:
            return self._remember(key, uri, "endpoint")
        return self._remember(key, own, "error" if err else "own")

    # ------------------------------------------------------------------ datasets
    def link_dataset(self, name):
        name = " ".join(str(name or "").split())
        if not name:
            return None, "own"
        key = f"dataset::{name.lower()}"
        if key in self.cache:
            self.stats["cache"] += 1
            return tuple(self.cache[key])
        own = self.builder.build_dataset_uri(name)
        if self.offline or self.fetcher is None:
            return self._remember(key, own, "own")
        uri, err = self._ask(self.fetcher.guess_dataset_uri, _variants(name, "dataset"))
        if uri:
            return self._remember(key, uri, "endpoint")
        return self._remember(key, own, "error" if err else "own")
