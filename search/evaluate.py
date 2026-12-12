import csv
import json
from collections import defaultdict
from math import isqrt, log2
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import binomtest, ttest_rel
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from search.index import BM25
from search.query import Query
from search.ranker import Search, corpus, read, dot, top


def save(name, rows):
    with open(f"results/{name}.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def grade(doc, target, parts):
    if doc == target:
        return 4
    patch, obj, _ = parts[doc]
    version, name, _ = parts[target]
    return 2 * (obj == name) + (patch == version)


def pairs(x, grades, graded):
    y = np.array(grades)
    diff = x[y == 4] - x[y < 4]
    w = 1 + 2 * (y[y < 4] >= 2)
    if not graded:
        return diff, w / w.sum()

    diffs, weights = [diff], [0.8 * w / w.sum()]
    groups = [x[y == level] for level in (3, 2, 1, 0) if level in y]
    for better, worse in zip(groups, groups[1:]):
        n = max(len(better), len(worse))
        i = np.arange(n)
        diffs.append(better[i % len(better)] - worse[i % len(worse)])
        weights.append(np.full(n, 0.2 / (len(groups) - 1) / n))
    mass = np.concatenate(weights)
    return np.vstack(diffs), mass / mass.sum()


def learn(samples, ridge):
    x = np.vstack([diff for diff, w in samples])
    mass = np.concatenate([w for diff, w in samples]) / len(samples)
    weights = np.zeros(x.shape[1])
    for _ in range(450):
        error = expit(-dot(x, weights))
        weights += 1.5 * (dot(x.T, mass * error) - ridge * weights)
    return weights.tolist()


def candidates(batch):
    ids, x, runs, allowed = batch
    base = runs.get("raw_reference", (ids[:36], x[:36, :15]))
    return {"ranknet": base, "patch_rank": (ids, x)}


def train(rows, batches, parts):
    models = {k: {} for k in range(6)}
    for method, ridge in [("ranknet", 0.035), ("patch_rank", 0.024)]:
        samples = []
        for row, batch in zip(rows, batches):
            ids, x = candidates(batch)[method]
            target = row["doc_id"]
            if target in ids:
                grades = [grade(d, target, parts) for d in ids]
                samples.append((int(row["fold"]), pairs(x, grades, method == "patch_rank")))
        for k in models:
            models[k][method] = learn([s for fold, s in samples if fold != k], ridge)
    Path("data/weights.json").write_text(json.dumps(models[0], indent=2))
    return models


def rankings(batch, model):
    ids, x, runs, allowed = batch
    result = {}
    for method in ["bm25", "dense", "rrf", "rrf_cross", "dense_cross"]:
        result[method] = [d for d, score in runs[method][:10]]
    for method, (docs, features) in candidates(batch).items():
        keep = allowed if method == "patch_rank" else [True] * len(docs)
        result[method] = Search.order(docs, features, keep, model[method])
    return result


def cp2(questions, grades):
    index = BM25(corpus(small=False)[0])
    scores = []
    for row in questions:
        ids = [d for d, score in index.search(row["query"], 10)]
        rels = grades[row["query_id"]]
        scores.append(forum_scores(ids, {d: rels[d] for d in ids}))
    print("BM25 CP2 nDCG@10:", np.mean([r["ndcg10"] for r in scores]), flush=True)
    return scores


def dcg(gains):
    return sum(g / log2(i + 2) for i, g in enumerate(gains[:10]))


def exact_scores(ids, target, parts, ideal):
    levels = [grade(d, target, parts) for d in ids]
    first = levels[0] if ids else 0
    topic = first >= 2 and parts[ids[0]][2] == parts[target][2]
    return dict(patch_at_1=first in (1, 3, 4), object_at_1=first >= 2, topic_at_1=topic,
                patch_object_at_1=first >= 3, exact_at_1=first == 4, exact_at_3=4 in levels[:3],
                exact_at_5=4 in levels[:5], exact_at_10=4 in levels,
                mrr10=1 / (levels.index(4) + 1) if 4 in levels else 0,
                utility1=first / 4, ndcg_struct10=dcg(levels) / ideal)


def forum_scores(ids, rels):
    gains = [2 ** rels[d] - 1 for d in ids]
    ideal = dcg(sorted([2 ** g - 1 for g in rels.values()], reverse=True))
    ranks = [r for r, gain in enumerate(gains, 1) if gain > 0]
    positives = sum(g > 0 for g in rels.values())
    ap = sum(i / r for i, r in enumerate(ranks, 1)) / max(1, positives)
    return dict(ndcg10=dcg(gains) / max(1, ideal), ap10=ap,
                rr10=1 / ranks[0] if ranks else 0, top1=gains[0] == 3)


def summary(scores, patches, metric, judged=0):
    rows = []
    best = np.array([float(r[metric]) for r in scores["patch_rank"]])
    for method, values in scores.items():
        row = dict(patches=patches, method=method, n=len(values))
        for key in values[0]:
            row[key] = np.mean([r[key] for r in values])
        if metric == "exact_at_3":
            levels = [r["utility1"] * 4 for r in values]
            for i, key in enumerate(["neither", "patch_only", "object_only", "both_only", "exact_hits"]):
                row[key] = levels.count(i)
        else:
            row["judged"] = 10 * len(values) if method == "bm25_cp2" else judged
        if method not in ("patch_rank", "bm25_cp2"):
            other = np.array([r[metric] for r in values])
            wins, losses = sum(best > other), sum(best < other)
            row.update(delta=np.mean(best - other), wins=wins, losses=losses, ties=len(best) - wins - losses)
            if metric == "exact_at_3":
                row["mcnemar_exact_p"] = binomtest(wins, wins + losses).pvalue
            else:
                row["t"], row["p"] = ttest_rel(best, other)
        rows.append(row)
    return rows


def ivf(x, queries):
    n = isqrt(len(x))
    with threadpool_limits(1), np.errstate(all="ignore"):
        km = KMeans(n_clusters=n, random_state=20260605, n_init=1).fit(x)
    cells = [np.flatnonzero(km.labels_ == i) for i in range(n)]
    extra = km.cluster_centers_.nbytes + sum(cell.nbytes for cell in cells)
    exact = [top(dot(x, q))[:10] for q in queries]
    rows = [dict(method="exact", nlist=0, nprobe=0, recall10=1, scan_count=len(x),
                 scan_fraction=1, index_bytes=x.nbytes)]
    for probes in [1, 2, 4, 8, 16, n]:
        recalls, sizes = [], []
        for q, gold in zip(queries, exact):
            dist = ((km.cluster_centers_ - q) ** 2).sum(axis=1)
            nearest = np.argsort(dist, kind="stable")[:probes]
            ids = np.sort(np.concatenate([cells[i] for i in nearest]))
            scores = dot(x[ids], q)
            found = ids[top(scores)[:10]]
            recalls.append(len(set(gold) & set(found)) / 10)
            sizes.append(len(ids))
        rows.append(dict(method="ivf", nlist=n, nprobe=probes,
                         recall10=np.mean(recalls), scan_count=np.mean(sizes), scan_fraction=np.mean(sizes) / len(x),
                         index_bytes=x.nbytes + extra))
    save("ivf", rows)


def evaluate():
    Path("results").mkdir(exist_ok=True)
    rows, questions = read("train"), read("queries")
    grades = defaultdict(dict)
    for row in read("qrels"):
        grades[row["query_id"]][row["doc_id"]] = int(row["grade"])
    baseline = cp2(questions, grades)
    top10, exact = [], []
    for patches in [7, 171]:
        print("Патчей в индексе:", patches, flush=True)
        engine = Search(small=patches == 7)
        parts = {d: row["title"].split(" | ") for d, row in engine.docs.items()}
        batches = [engine.inputs(Query(row["query"], engine), compare=True) for row in rows]
        if patches == 7:
            models = train(rows, batches, parts)
        scores = defaultdict(list)
        for row, batch in zip(rows, batches):
            target = row["doc_id"]
            ideal = dcg(sorted([grade(d, target, parts) for d in parts], reverse=True))
            for method, ids in rankings(batch, models[int(row["fold"])]).items():
                scores[method].append(exact_scores(ids, target, parts, ideal))
                top10.extend(dict(patches=patches, query_id=row["query_id"], method=method, rank=i, doc_id=d)
                             for i, d in enumerate(ids, 1))
        for result in summary(scores, patches, "exact_at_3"):
            print(f"{result['method']} Accuracy@3 = {result['exact_at_3']:.2%}")
            exact.append(result)
    save("exact", exact)

    scores = defaultdict(list)
    for row in questions:
        q = row["query_id"]
        runs = rankings(engine.inputs(Query(row["query"], engine), compare=True), models[0])
        for method, ids in runs.items():
            scores[method].append(forum_scores(ids, grades[q]))
            top10.extend(dict(patches=171, query_id=q, method=method, rank=i, doc_id=d)
                         for i, d in enumerate(ids, 1))
    scores["bm25_cp2"] = baseline
    save("graded", summary(scores, 171, "ndcg10", sum(len(g) for g in grades.values())))
    save("top10", top10)
    ivf(engine.X, engine.bi.encode([r["query"] for r in questions]))
