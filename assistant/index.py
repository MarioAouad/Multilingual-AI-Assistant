"""Page-local token offsets are the common coordinate system for search and evaluation."""
import json
import math
import os
import re
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import models
from .config import PDF_DIR, ROOT
from .corpus import extract, digest, locator

DATA = ROOT / ".data"
TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+|[^\s]", re.UNICODE)
STOP = set(
    "a an the in and of is was were be been being when what where who how on do does did "
    "why about show me explain for to by are it its that this these those from which can "
    "could would should will you your we our they them their there please as at with give "
    "my draw diagram many much go goes going through into onto over under also some such "
    "tell have has had each".split()
)
STRATEGIES = ("300", "600", "heading", "semantic")
BUDGET = 1200


def normalize_term(word):
    if len(word) <= 3 or word.endswith(("ss", "us", "is", "ous", "ics")):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "zes")):
        return word[:-2]
    if word.endswith("s"):
        return word[:-1]
    return word


def terms(text):
    out = []
    for s in TOKEN.findall(text.casefold()):
        if s in STOP or not s[0].isalnum():
            continue
        norm = normalize_term(s)
        if norm not in STOP:
            out.append(norm)
    return out


def offsets(page):
    return [m.start() for m in TOKEN.finditer(page["text"])] + [len(page["text"])]


def span(page, start, end):
    return page["text"][page["offsets"][start]:page["offsets"][end]].strip()


def windows(page, strategy, model):
    off = page["offsets"]
    length = len(off) - 1
    if not length:
        return
    if strategy in ("300", "600"):
        size = int(strategy)
        for i in range(0, length, size - size * 15 // 100):
            yield i, min(i + size, length)
            if i + size >= length:
                break
        return
    if strategy == "heading":
        starts = {0, length}
        for heading in page["headings"]:
            if len(heading) > 4:
                pos = page["text"].find(heading)
                if pos >= 0:
                    starts.add(int(np.searchsorted(off, pos)))
        cuts = sorted(starts)
        for lo, hi in zip(cuts, cuts[1:]):
            for i in range(lo, hi, 400):
                yield i, min(i + 400, hi)
        return
    # Compare short, sentence-aligned passages. Split at weak adjacent similarities.
    boundaries = [0]
    for i in range(1, length):
        if i - boundaries[-1] >= 100 or (i - boundaries[-1] >= 42 and
                                         page["text"][off[i-1]] in ".!?"):
            boundaries.append(i)
    boundaries.append(length)
    if len(boundaries) <= 3:
        yield 0, length
        return
    vectors = models.embed([span(page, l, r) for l, r in zip(boundaries, boundaries[1:])], model)
    similarity = (vectors[:-1] * vectors[1:]).sum(axis=1)
    threshold = np.quantile(similarity, .30)
    start = 0
    for i, cut in enumerate(boundaries[1:-1]):
        if cut - start >= 340 or (cut - start >= 100 and similarity[i] <= threshold):
            yield start, cut
            start = cut
    yield start, length


def make_chunks(pages, strategy, model):
    chunks = []
    for p in pages:
        covered = 0
        for start, end in windows(p, strategy, model):
            if not 0 <= start <= covered < end < len(p["offsets"]):
                raise ValueError(f"Invalid chunk on {p['id']}")
            covered = end
            text = span(p, start, end)
            prior = p["text"][:p["offsets"][start]+1]
            heading = max(p["headings"], key=lambda h: prior.rfind(h), default="")
            if heading not in prior:
                heading = next((h for h in p["headings"] if h in text), "")
            chunks.append(dict(page=p["id"], start=start, end=end, length=end-start,
                               id=f"{p['id']}:{start}-{end}", heading=heading, text=text))
        if covered != len(p["offsets"]) - 1:
            raise ValueError("Incomplete page coverage")
    return chunks


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def ingest_documents(input_directory=PDF_DIR, *, sparse=False, root=DATA):
    input_directory = Path(input_directory)
    if not any(p.is_file() for p in input_directory.glob("*.pdf")):
        raise ValueError(f"No PDFs found in {input_directory}. Add PDFs or use --directory.")
    versions = {} if sparse else models.versions()
    if not sparse and models.A not in versions:
        raise models.Unavailable(f"Missing embedding model. Run ollama pull {models.A}")
    start = time.perf_counter()
    build = uuid.uuid4().hex[:12]
    folder = root / build
    folder.mkdir(parents=True)
    data = extract(input_directory, folder)
    for p in data["pages"]:
        p["offsets"] = offsets(p)
    expected = {f"{s['book']}-{n}" for s in data["sources"] for n in range(1, s["count"]+1)}
    if expected != {p["id"] for p in data["pages"]}:
        raise ValueError("Incomplete page references")
    for p in data["pages"]:
        if p["printed"] != locator(p["book"], p["pdf"]):
            raise ValueError("Invalid locator")
        for a in p["assets"]:
            x, y, r, b = a["box"]
            if not 0 <= x < r or not 0 <= y < b:
                raise ValueError("Invalid source bounds")
    data.update(build=build, model=None if sparse else models.A, versions=versions, counts={})
    for strategy in STRATEGIES[:3] if sparse else STRATEGIES:
        print("Indexing", strategy, flush=True)
        chunks = make_chunks(data["pages"], strategy, models.A)
        save(folder / f"{strategy}.json", chunks)
        if not sparse:
            matrix = models.embed([c["text"] for c in chunks], models.A)
            np.save(folder / f"{strategy}-A.npy", matrix)
        data["counts"][strategy] = len(chunks)
    data["seconds"] = round(time.perf_counter() - start, 3)
    save(folder / "index.json", data)
    pointer = root / (build + ".tmp")
    pointer.write_text(build, encoding="ascii")
    os.replace(pointer, root / "current")
    return data


class Index:
    def __init__(self, root=DATA, strategy="300", mode=None, variant="A"):
        self.folder = root / (root / "current").read_text(encoding="ascii").strip()
        self.data = load(self.folder / "index.json")
        self.pages = {p["id"]: p for p in self.data["pages"]}
        self.assets = [(p, a) for p in self.pages.values() for a in p["assets"]]
        self.chunks = load(self.folder / f"{strategy}.json")
        self.strategy, self.variant = strategy, variant
        self.mode = mode or ("hybrid" if self.data["model"] else "bm25")
        self.model = self.data["model"] if variant == "A" else models.B
        self.vectors = None
        if self.mode != "bm25":
            self.vector_version = self.data["versions"].get(self.model)
            if variant == "B":
                metadata = load(self.folder / "benchmark.json")
                self.model = metadata.get("model_b", models.B)
                self.vector_version = metadata["models"].get(self.model)
            self.vectors = np.load(self.folder / f"{strategy}-{variant}.npy", allow_pickle=False)
            if len(self.vectors) != len(self.chunks):
                raise ValueError("Vector count does not match chunks")
        self.postings = defaultdict(list)
        lengths = []
        for i, chunk in enumerate(self.chunks):
            words = terms(chunk["text"])
            lengths.append(len(words))
            for term, freq in Counter(words).items():
                self.postings[term].append((i, freq))
        self.norm = 1.5 * (.25 + .75 * np.array(lengths) / max(1, np.mean(lengths)))

    def check_sources(self):
        for s in self.data["sources"]:
            if digest(self.folder / (s["book"] + ".pdf")) != s["sha256"]:
                raise ValueError("Indexed PDF changed. Rebuild the index.")

    def check_model(self):
        if self.mode != "bm25" and (not self.vector_version or
                                   models.versions().get(self.model) != self.vector_version):
            raise models.Unavailable("Embedding model changed. Rebuild the index and benchmark.")

    def rank(self, query, vector=None, mode=None):
        active_mode = mode or self.mode
        lists = []
        if active_mode != "semantic":
            scores = Counter()
            for word in set(terms(query)):
                docs = self.postings.get(word, [])
                idf = math.log((len(self.chunks)+1) / (len(docs)+.5))
                for i, freq in docs:
                    scores[i] += idf * freq * 2.5 / (freq + self.norm[i])
            lists.append([i for i, _ in scores.most_common()])
        if active_mode != "bm25":
            if vector is None:
                vector = models.embed([query], self.model, query=True)[0]
            lists.append(np.argsort(-(self.vectors @ vector)).tolist())
        if len(lists) == 1:
            return lists[0]
        fusion = Counter()
        for ranking in lists:
            for pos, i in enumerate(ranking):
                fusion[i] += 1 / (60 + pos + 1)
        return [i for i, _ in fusion.most_common()]

    def retrieve_chunks(self, english_query, top_k=20, vector=None, mode=None):
        return [self.chunks[i] for i in self.rank(english_query, vector, mode=mode)[:top_k]]

    def pack(self, ranked, budget=BUDGET):
        used, result = set(), []
        for c in ranked:
            page = self.pages[c["page"]]
            start = None
            for i in range(c["start"], c["end"] + 1):
                key = (page["id"], i)
                if i < c["end"] and key not in used and len(used) < budget:
                    used.add(key)
                    if start is None:
                        start = i
                elif start is not None:
                    result.append(dict(page=page["id"], start=start, end=i,
                                       id=f"{page['id']}:{start}-{i}", text=span(page, start, i)))
                    start = None
            if len(used) == budget:
                break
        return result
