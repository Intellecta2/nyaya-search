"""Rank English constitutional passages for English or Hindi questions."""
import json
import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from sklearn.feature_extraction.text import TfidfVectorizer
from data import prepare


def load():
    prepare()
    docs, queries = {}, {}
    for split in ("train", "validation", "test"):
        queries[split] = {}
        with open(split+".jsonl") as stream:
            for r in map(json.loads, stream):
                key = r["article"]
                if r["id"].endswith("t5_ent_en"):
                    body, sep, _ = r["input"].partition("\n\nHypothesis:")
                    assert sep and key not in docs and body.startswith("Premise: ")
                    docs[key] = body[9:]
                if r["task_type"] == "retrieval":
                    queries[split].setdefault(key, {})[r["language"]] = r["input"]
    assert len(docs) == sum(map(len, queries.values())) == 465
    assert all(set(q) == {"en", "hi"} for s in queries.values() for q in s.values())
    assert set(docs) == set().union(*queries.values())
    return docs, queries


def vector(chars):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)) if chars else TfidfVectorizer()


class Index:
    def __init__(self, docs, train):
        self.keys = list(docs)
        self.english = []
        for chars in [False, True]:
            v = vector(chars)
            self.english.append((v, v.fit_transform(docs.values())))
        self.hindi = vector(True)
        self.h = self.hindi.fit_transform([q["hi"] for q in train.values()])
        self.targets = self.direct([q["en"] for q in train.values()])["blend"]
        self.kernel = (self.h @ self.h.T).toarray()

    def direct(self, questions):
        word, char = [(v.transform(questions) @ x.T).toarray() for v, x in self.english]
        return dict(word=word, char=char, blend=(word+char)/2)

    def cross(self, questions, penalty):
        similarity = (self.hindi.transform(questions) @ self.h.T).toarray()
        if penalty is None:
            return self.targets[similarity.argmax(1)]
        weights = solve(self.kernel + penalty*np.eye(self.h.shape[0]),
                        similarity.T, assume_a="pos")
        return np.einsum("tq,td->qd", weights, self.targets)


def measure(keys, gold, scores):
    # Average tied positions, including zero-overlap queries.
    rows = []
    for key, row in zip(gold, scores, strict=True):
        value = row[keys.index(key)]
        rank = 1 + int((row > value).sum()) + (int((row == value).sum())-1)/2
        rows.append(dict(target=key, rank=rank, first=keys[row.argmax()]))
    ranks = np.array([r["rank"] for r in rows])
    return dict(mrr=np.mean(1/ranks), hit1=np.mean(ranks <= 1),
                hit5=np.mean(ranks <= 5), cases=rows)


def benchmark(index, queries):
    def batch(split, lang):
        return [q[lang] for q in queries[split].values()]
    dev = queries["validation"]
    grid = {p: measure(index.keys, dev, index.cross(batch("validation", "hi"), p))["mrr"]
            for p in (.001, .01, .1, 1., 10.)}
    penalty = max(grid, key=grid.get)
    scores = index.direct(batch("test", "en"))
    hindi = batch("test", "hi")
    scores["hi_direct"] = index.direct(hindi)["blend"]
    scores["hi_nearest"] = index.cross(hindi, None)
    scores["hi_ridge"] = index.cross(hindi, penalty)
    return dict(validation=grid, penalty=penalty, test={
        k: measure(index.keys, queries["test"], s) for k, s in scores.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query")
    parser.add_argument("--lang", choices=["hi", "en"], default="en")
    args = parser.parse_args()
    docs, queries = load()
    index = Index(docs, queries["train"])
    if args.query:
        if args.lang == "hi":
            penalty = json.loads(Path("results.json").read_text())["penalty"]
            scores = index.cross([args.query], penalty)
        else:
            scores = index.direct([args.query])["blend"]
        for i in np.argsort(-scores[0])[:5]:
            key = index.keys[i]
            print(key, round(scores[0, i], 4), docs[key][:160])
    else:
        result = benchmark(index, queries)
        Path("results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
