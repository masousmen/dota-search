import json
import re
from pathlib import Path

from search.index import tokenize

DATA = Path("data")
words = json.loads((DATA / "terms.json").read_text(encoding="utf-8"))
slots = json.loads((DATA / "slots.json").read_text(encoding="utf-8"))
stable = slots.pop("stable")
aliases = {**words["slang"], **words["aliases"]}
stop = set(words["stop"])
filler = set(words["filler"])
lemma = {}
for group in words["groups"]:
    for word in group.split():
        lemma[word] = group.split()[0]

rules = [re.compile(s, re.I) for s in words["mechanics"]]
specific = set(range(len(rules) - 2))
version = re.compile(r"\b[67]\.\d{2}[a-z]?\b", re.I)
heading = re.compile(r"^(?:(?:now |new )?(?:ability )?(?:is |granted by )?(?:upgraded (?:with|by) )?"
                     r"aghanim.s (?:scepter|shard)(?: upgrade)?(?: reworked)?|new (?:ability|innate ability)|ability reworked)[.!]?$", re.I)


def terms(text):
    return {lemma.get(w, w) for w in tokenize(text) if w not in stop}


def mechanics(text):
    return {i for i, pattern in enumerate(rules) if pattern.search(text)}


def clean(text):
    return " " + " ".join(tokenize(text)) + " "


def expand(text, slang=False):
    if slang:
        text = text.replace("’", "'").replace("‘", "'").replace(chr(96), "'")
        text = re.sub(r"\b[a-zA-Z]+\b", lambda m: replace(m[0], text, words["slang"]), text)
        text = re.sub(r"\b(lv|lvl)(\d+)\b", r"level \2", text, flags=re.I)
    return re.sub(r"\b[a-zA-Z]+\b", lambda m: replace(m[0], text, words["aliases"]), text)


def replace(word, text, table):
    if word == "AM":
        return "Anti-Mage"
    if word.lower() == "void" and re.search("faceless void|void (spirit|stone)", text, re.I):
        return word
    full = table.get(word.lower(), word)
    if full.lower() in text.lower() and (table is words["slang"] or word.lower() in full.lower()):
        return word
    return full


def direction(text, wide=False):
    text = text.lower()
    if wide:
        text = text.replace("’", "'")
    down, up = words["polarity" if wide else "direction"]
    if re.search(down, text):
        return -1
    if re.search(up, text):
        return 1
    return 0


number = "|".join(sorted(words["keys"], key=len, reverse=True))
noun = r"(?:skill|ability|spell|button|скилл?[а-я]*|спелл?[а-я]*|абилк[а-я]*|способност[а-я]*)"
right = r"(?![\w/%]|\.\d|[-–]\d)"
after = rf"{noun}\s*[:=-]?\s*(?:number|no\.?|номер|[#№])?\s*({number}){right}"
before = rf"({number})[\s-]+{noun}\b"
explicit = re.compile(rf"(?<![\w./+%-])(?:{after}|{before}|[#№]\s*([1-4]){right})", re.I)
units = r"(?!\s*(?:s|secs?|seconds?|ms|minutes?|stacks?|charges?|times?|levels?|hp|armor|gold|attacks?|hits?|points?|targets?|str|agi|int|strength|agility|intelligence)\b|[- ]second\b)"


def buttons(hero, text):
    def spell(m):
        key = (m[1] or m[2] or m[3]).lower()
        prefix = text[:m.start()].rstrip(" -")
        if key == "second" and prefix[-1:].isdigit():
            return m[0]
        if m[2] and re.search(r"\b(level|lvl|lv|tier|rank|for|lasts?)$", prefix, re.I):
            return m[0]
        if m[1] and re.match(r"\s*(ms|s|secs?|seconds?|minutes?|times?|stacks?|charges?)\b", text[m.end():], re.I):
            return m[0]
        return words["keys"][key]

    text = explicit.sub(spell, text)
    names = [hero] + [a for a in aliases if aliases[a] == hero]
    if " " in hero:
        names.append("".join(w[0] for w in hero.split()))
    names = "|".join(map(re.escape, names))
    bare = rf"(?<!\w)((?:{names})(?:['’]s)?\s+)([1-4](?:st|nd|rd|th)?|first|second|third|fourth){right}{units}"

    def digit(m):
        key = m[2].lower()
        if key == "first" and text[m.end():].strip():
            return m[0]
        if re.search(r"\b(level|lvl|tier|rank)\s*$", text[:m.start()], re.I):
            return m[0]
        return m[1] + words["keys"].get(key, m[2])
    return re.sub(bare, digit, text, flags=re.I)


def spells(hero, text, patches, index):
    found = re.findall(r"(?<![\w/])(?:([qwer])(?!/)|ult(?:i|imate)?|ульт(?:а|у|ой)?)\b", text.lower())
    keys = {k or "r" for k in found}
    if len(keys) != 1:
        return {}, False
    key = keys.pop()
    hard = bool(re.search(r"\b[qwer]\b", text, re.I))
    if (hard and not index.small) or patches:
        mapping = {v: slots.get(v, {}).get(hero, {}).get(key) for v in patches or slots}
    else:
        name = stable.get(hero, {}).get(key)
        mapping = dict.fromkeys(index.versions, name) if name else {}
    return mapping, hard and bool(mapping)


def matches(names, text):
    return {name for name, label in names.items() if label in text}


def remove_names(text, names):
    for name in sorted(names, key=lambda x: (-len(x), x)):
        text = text.replace(clean(name), " ")
    return text


class Query:
    def __init__(self, raw, index):
        self.raw = raw
        self.patches = set(version.findall(raw.lower()))
        text = clean(expand(raw, slang=True))
        names = matches(index.names, text)
        self.objects = {a for a in names if not any(a != b and index.names[a] in index.names[b] for b in names)}
        self.skills = matches(index.skills, text)
        self.owners = {index.owner[s] for s in self.skills if s in index.owner}
        self.hero, self.spells, self.hard = None, {}, False
        heroes = self.objects & index.heroes
        if len(heroes) == 1:
            self.hero = heroes.pop()
            raw = buttons(self.hero, raw)
            self.spells, self.hard = spells(self.hero, raw, self.patches, index)

        self.text = raw
        self.expanded = expand(raw, slang=True)
        focus = remove_names(clean(self.expanded), self.objects)
        focus = remove_names(focus, self.skills)
        self.words = terms(focus) - filler
        self.flags = mechanics(focus)
        self.sign = direction(raw, wide=True)
        self.item = bool(re.search(r"\b(item|gear)\b", raw, re.I))
        self.broad = bool(re.search(r"what (the .* )?is |what does .*do|how (does|do).*work|what .*mean", raw, re.I))
        spells_found = sorted(set(self.spells.values()) - {None})
        self.phrase = " ".join([self.expanded] + spells_found)
        rest = remove_names(clean(version.sub(" ", self.expanded)), self.objects).strip()
        self.timeline = self.hard and len(self.objects) == 1 and re.fullmatch(r"(s )?[qwer]", rest)
        self.invalid_slot = not self.spells and re.search(r"\b((fifth|sixth|[56](th)?) (spell|skill|ability)|(skill|spell|ability) [#№]?[56])\b", raw, re.I)
