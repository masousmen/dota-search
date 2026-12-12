import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def tokenize(text):
    return re.findall(r"\d+(?:\.\d+)*|[^\W\d_]+", text.lower())


def by_score(pairs):
    return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))


class BM25:
    def __init__(self, docs, k1=1.5, b=0.25):
        self.k1 = k1
        self.index = defaultdict(dict)
        lengths = {}
        for doc, row in docs.items():
            words = tokenize(row["title"] + " " + row["text"])
            lengths[doc] = len(words)
            for term, freq in Counter(words).items():
                self.index[term][doc] = freq
        avg = sum(lengths.values()) / len(docs)
        self.norm = {d: k1 * (1 - b + b * n / avg) for d, n in lengths.items()}

    def search(self, query, k=100):
        scores = dict.fromkeys(self.norm, 0.0)
        for term, count in Counter(tokenize(query)).items():
            postings = self.index.get(term, {})
            df = len(postings)
            idf = math.log(1 + (len(scores) - df + 0.5) / (df + 0.5))
            for doc, freq in postings.items():
                weight = freq * (self.k1 + 1) / (freq + self.norm[doc])
                scores[doc] += count * idf * weight
        return by_score(scores.items())[:k]


def score_rrf(*rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, (doc, _) in enumerate(ranking, 1):
            scores[doc] += 1 / (k + rank)
    return by_score(scores.items())[:100]


def rerank(ranking, logits, depth=10):
    head = [(doc, logits[doc]) for doc, _ in ranking[:depth]]
    return by_score(head) + ranking[depth:]


MODELS = {
    "bi": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "cross": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
}


class MiniLM:
    def __init__(self, role):
        self.bi = role == "bi"
        repo, revision = MODELS[role]
        folder = Path("models") / role
        folder.mkdir(parents=True, exist_ok=True)
        for name in ["tokenizer.json", "onnx/model.onnx"]:
            path = folder / Path(name).name
            if not path.exists():
                print("Загрузка", path, flush=True)
                with urlopen(f"https://huggingface.co/{repo}/resolve/{revision}/{name}") as response:
                    path.write_bytes(response.read())

        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(max_length=256 if self.bi else 512)
        self.tok.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])

    def encode(self, inputs, batch=32):
        inputs = list(inputs)
        lengths = [len(x) if self.bi else len(x[1]) for x in inputs]
        order = np.argsort(lengths, kind="stable")
        blocks = []
        for start in range(0, len(inputs), batch):
            tokens = self.tok.encode_batch([inputs[i] for i in order[start:start + batch]])
            features = {
                "input_ids": np.array([t.ids for t in tokens]),
                "attention_mask": np.array([t.attention_mask for t in tokens]),
                "token_type_ids": np.array([t.type_ids for t in tokens]),
            }
            h = self.net.run(None, features)[0]
            if self.bi:
                mask = features["attention_mask"].astype(np.float32)[:, :, None]
                mean = (h * mask).sum(axis=1) / mask.sum(axis=1)
                blocks.append(mean / np.linalg.norm(mean, axis=1, keepdims=True))
            else:
                blocks.append(h[:, 0])
        return np.concatenate(blocks)[np.argsort(order)]


def vectors(bi, texts, bodies, small=False):
    path = Path("data/small.npz" if small else "data/full.npz")
    if path.exists():
        with np.load(path) as cache:
            return cache["X"], cache["effects"]
    print(f"Индексация {len(texts)} документов", flush=True)
    X = bi.encode(texts)
    unique = list(dict.fromkeys(bodies))
    ids = {text: i for i, text in enumerate(unique)}
    effects = bi.encode(unique)[[ids[text] for text in bodies]]
    np.savez(path, X=X, effects=effects)
    return X, effects
