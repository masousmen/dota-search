import csv
import json
import math
from collections import Counter, defaultdict

import numpy as np

from search import query as q
from search.index import BM25, MiniLM, rerank, score_rrf, vectors


def read(name):
    with open(f"data/{name}.csv", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def corpus(small=False):
    urls = {r["patch"]: r["url"] for r in read("coverage")}
    docs, neighbors = {}, {}
    for row in read("changes"):
        if small and row["small"] == "0":
            continue
        d = row["doc_id"]
        title = " | ".join([row["patch"], row["object"], row["topic"]])
        docs[d] = dict(doc_id=d, title=title, text=row["text"], url=urls[row["patch"]])
        neighbors[d] = row["neighbors7" if small else "neighbors"].split()
    return docs, neighbors


def dot(matrix, vector):
    return np.einsum("ij,j->i", matrix, vector)


def top(scores):
    return np.argsort(-scores, kind="stable")


class Search:
    def __init__(self, small=False):
        self.small = small
        self.docs, neighbors = corpus(small)
        self.ids = list(self.docs)
        self.pos = {d: i for i, d in enumerate(self.ids)}
        self.near = [[self.pos[n] for n in neighbors[d]] for d in self.ids]
        self.parts = [r["title"].split(" | ") for r in self.docs.values()]
        self.bodies = [r["text"] for r in self.docs.values()]
        self.texts = [r["title"] + " " + r["text"] for r in self.docs.values()]
        self.versions = {p for p, _, _ in self.parts}
        self.bm25 = BM25(self.docs)
        self.bi, self.cross = MiniLM("bi"), MiniLM("cross")
        self.X, self.effects = vectors(self.bi, self.texts, self.bodies, small)

        self.names = {name: q.clean(name) for _, name, _ in self.parts}
        self.heroes = {name for _, name, t in self.parts if t not in ("Item", "Neutral item")}
        owners = defaultdict(set)
        for _, name, topic in self.parts:
            if topic not in ("Hero", "Talent", "Item", "Neutral item"):
                owners[topic].add(name)
        self.skills = {s: q.clean(s) for s in owners}
        self.owner = {}
        for skill, names in owners.items():
            if len(names) == 1 and skill.lower() not in q.words["ambiguous"]:
                self.owner[skill] = names.pop()

        self.tokens = [q.terms(s) for s in self.bodies]
        freq = Counter(w for tokens in self.tokens for w in tokens)
        self.idf = {w: math.log((len(self.ids) + 1) / (n + 1)) + 1 for w, n in freq.items()}
        self.titles = [q.terms(name + " " + topic) for _, name, topic in self.parts]
        self.clean = [q.clean(s) for s in self.bodies]
        self.flags = [q.mechanics(s) for s in self.bodies]
        self.direction = [q.direction(s) for s in self.bodies]
        self.sign = [q.direction(s, wide=True) for s in self.bodies]
        self.heading = [bool(q.heading.match(s)) for s in self.bodies]

    def spell_match(self, i, query):
        patch, name, skill = self.parts[i]
        spell = query.spells.get(patch)
        if name != query.hero or not spell:
            return False
        return spell in skill.split(" · ") or q.clean(spell) in self.clean[i]

    def hints(self, query):
        rows = []
        total = sum(self.idf.get(w, 4) for w in sorted(query.words)) or 1
        size = len(query.flags) + len(query.flags & q.specific)
        for i, (_, name, skill) in enumerate(self.parts):
            entity, owner = name in query.objects, name in query.owners
            ability = skill in query.skills
            slot = self.spell_match(i, query)
            matched = query.flags & self.flags[i]
            overlap = (len(matched) + len(matched & q.specific)) / max(1, size)
            weight = sum(self.idf[w] for w in sorted(query.words & self.tokens[i]))
            item = query.item and skill in ("Item", "Neutral item")
            definition = query.broad and self.bodies[i].startswith(("Passive:", "Active:", "Toggle:"))
            related = entity or owner or ability or slot
            rows.append([entity, ability, owner, slot, overlap, weight / total, self.sign[i] * query.sign,
                         self.heading[i], item, definition, related * overlap])
        return np.array(rows, dtype=float)

    def candidates(self, text, patches, hints=None, hard=False):
        alt = q.expand(text)
        clean = q.clean(alt)
        names, skills = q.matches(self.names, clean), q.matches(self.skills, clean)
        focus = q.remove_names(clean, names)
        words = q.terms(focus)
        numbers = {w for w in words if w[0].isdigit()}
        sign = q.direction(text)
        total = sum(self.idf.get(w, 5) for w in sorted(words)) or 1

        a, b, c = self.bi.encode([text, alt, focus.strip() if words else alt])
        dense, expanded, body = dot(self.X, a), dot(self.X, b), dot(self.effects, c)
        sparse = self.bm25.search(text)
        semantic = [(self.ids[i], dense[i]) for i in top(dense)[:100]]
        hybrid = score_rrf(sparse, semantic)
        scores = dict(self.bm25.search(alt, len(self.ids)))
        scale = max(scores.values()) or 1
        features = []
        for i, (patch, name, skill) in enumerate(self.parts):
            overlap = sum(self.idf[w] for w in sorted(words & self.tokens[i]))
            coverage = len(words & (self.tokens[i] | self.titles[i])) / max(len(words), 1)
            features.append([dense[i], expanded[i], body[i], scores[self.ids[i]] / scale,
                             overlap / total, coverage, name in names, skill in skills, patch in patches,
                             sign * self.direction[i], bool(numbers & self.tokens[i])])
        x = np.array(features, dtype=float)

        prior = dot(x, [.32, .42, .34, .10, .18, .12, .43, .28, .30, .055, .07])
        selected = set()
        for d, score in semantic[:10] + hybrid[:10]:
            i = self.pos[d]
            if not patches or self.parts[i][0] in patches:
                selected.add(i)
        for i in top(prior):
            if not patches or self.parts[i][0] in patches:
                selected.add(i)
            if len(selected) == 36:
                break
        idx = sorted(selected)

        if hints is not None:
            extra = dot(hints, [.56, .36, .25, .58, .45, .26, .085, -.18, .075, .12, .19])
            priority = .70 * prior + extra
            if hard and not self.small:
                priority += 5 * hints[:, 3]
            for i in top(priority):
                if i not in selected and (not patches or self.parts[i][0] in patches):
                    idx.append(i)
                if len(idx) == len(selected) + 12:
                    break

        ids = [self.ids[i] for i in idx]
        original = self.cross.encode([(text, self.texts[i]) for i in idx], batch=16).astype(float)
        pairs, context, length = [], [], []
        for i in idx:
            _, name, skill = self.parts[i]
            pairs.append((alt, f"{name}, {skill}. {self.bodies[i]}"))
            context.append(max((body[j] for j in self.near[i]), default=0))
            length.append(math.log1p(min(80, len(self.bodies[i].split()))) / math.log(81))
        revised = self.cross.encode(pairs, batch=16).astype(float)
        base = np.column_stack([x[idx], original / 10, revised / 10, context, length])
        runs = dict(bm25=sparse, dense=semantic, rrf=hybrid)
        if not patches:
            logits = dict(zip(ids, original))
            runs["rrf_cross"] = rerank(hybrid, logits)
            runs["dense_cross"] = rerank(semantic, logits)
        return ids, base, runs

    def inputs(self, query, compare=False):
        hints = self.hints(query)
        ids, base, runs = self.candidates(query.text, query.patches, hints, query.hard)
        if compare and query.text != query.raw:
            old_ids, old_x, runs = self.candidates(query.raw, query.patches)
            runs["raw_reference"] = (old_ids, old_x)
        idx = [self.pos[d] for d in ids]
        pairs, context = [], []
        for i in idx:
            _, name, skill = self.parts[i]
            title = " ".join(self.bodies[j] for j in self.near[i] if self.heading[j])
            pairs.append((query.phrase, f"{name} {skill}. {self.bodies[i]} {title}".strip()))
            context.append(max((hints[j, 4] for j in self.near[i]), default=0))
        cross = self.cross.encode(pairs, batch=16).astype(float) / 10
        local = hints[idx]
        x = np.column_stack([base, local[:, :9], context, local[:, 9], cross, local[:, 10]])
        allowed = [not query.hard or bool(hints[i, 3]) for i in idx]
        specific = query.flags & q.specific
        if query.hard and specific and not any(ok and self.flags[i] & specific for i, ok in zip(idx, allowed)):
            allowed = [False] * len(idx)
        return ids, x, runs, allowed

    @staticmethod
    def order(ids, features, allowed, weights):
        scores = dot(features, weights)
        return [ids[i] for i in top(scores) if allowed[i]][:10]

    def search(self, raw):
        query = q.Query(raw, self)
        if query.invalid_slot or (query.patches and query.patches.isdisjoint(self.versions)):
            return []

        if query.timeline:
            hits = []
            for i, (patch, name, topic) in enumerate(self.parts):
                if self.spell_match(i, query):
                    direct = query.spells[patch] in topic.split(" · ")
                    hits.append((patch, direct, topic != "Talent", self.ids[i]))
            hits.sort(key=lambda hit: hit[:3], reverse=True)
            ids = [hit[3] for hit in hits[:10]]
        else:
            weights = json.loads((q.DATA / "weights.json").read_text())["patch_rank"]
            ids, features, _, allowed = self.inputs(query)
            ids = self.order(ids, features, allowed, weights)
        return [dict(self.docs[d], rank=i) for i, d in enumerate(ids, 1)]
