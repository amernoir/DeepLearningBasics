#!/usr/bin/env python3
"""Работа 1: языковая модель из счетчиков + свой BPE.

Скрипт самодостаточен: скачивает корпус, считает биграммную модель со
сглаживанием Лапласа, генерирует текст с температурой, считает правдоподобие
и перплексию, затем учит BPE на всем корпусе. Результаты пишутся в
pt01/artifacts/bigram.json и pt01/artifacts/bpe.json.

Разрешены только стандартная библиотека и numpy.
Запуск:
    python pt01/run.py          # полный прогон (>= 1500 слияний BPE)
    python pt01/run.py --fast   # быстрый прогон (>= 200 слияний BPE)
"""

from __future__ import annotations

import argparse
import collections
import heapq
import json
import math
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS_PATH = HERE / "corpus.txt"

CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)

WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
END_OF_WORD = "</w>"
SEED = 42

VAL_FRACTION = 0.10
N_GEN_WORDS = 30
GEN_STARTS = ("князь", "она")
GEN_TEMPERATURES = (0.5, 1.0, 2.0)
# alpha=0.1 при V=45k отдает сглаживанию ~77% массы для частого слова
# (c("князь")=1321 против alpha*V=4531) — контекст перестает влиять.
# Задание фиксирует alpha=0.01 для правдоподобия и для сравнения с трансформером
# во второй работе; минимум перплексии лежит около 0.003, его считаем для себя.
ALPHA = 0.01
PERPLEXITY_ALPHAS = (1.0, 0.1, 0.01, 0.003)
N_SHUFFLES = 200
N_SENTENCE_WORDS = 12
SENTENCE_STRIDE = 7

BPE_MIN_FREQ = 2          # hapax-слова не нужны: их слияния не повторяются
BPE_MERGES_FULL = 1600    # требование: >= 1500
BPE_MERGES_FAST = 250     # требование: >= 200

BPE_EXAMPLE_WORDS = (
    "наполеон",
    "сказала",
    "неудовольствие",
    "князь",
    "пьер",
    "москва",
)


# ---------------------------------------------------------------------------
# корпус
# ---------------------------------------------------------------------------

def download_corpus(path: Path = CORPUS_PATH) -> Path:
    """Скачать корпус, если его еще нет. В репозиторий он не кладется."""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".txt.tmp")
    urllib.request.urlretrieve(CORPUS_URL, tmp)
    tmp.replace(path)
    return path


def normalize(text: str) -> str:
    return text.lower().replace("ё", "е")


def tokenize(text: str) -> list[str]:
    """Слова регуляркой; знаки препинания и цифры выбрасываются."""
    return WORD_RE.findall(normalize(text))


def load_words() -> list[str]:
    text = download_corpus().read_text(encoding="utf-8")
    return tokenize(text)


# ---------------------------------------------------------------------------
# биграммная модель
# ---------------------------------------------------------------------------

class BigramLM:
    """P(w | v) = (c(v, w) + alpha) / (c(v) + alpha * V)."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = float(alpha)
        self.word2idx: dict[str, int] = {}
        self.idx2word: list[str] = []
        self.unigram = np.zeros(0, dtype=np.int64)
        self.bigrams: dict[int, dict[int, int]] = {}

    def fit(self, words: list[str]) -> "BigramLM":
        # словарь по убыванию частоты, при равенстве — по алфавиту: порядок
        # фиксирован, чтобы прогоны были воспроизводимы
        counts = collections.Counter(words)
        vocab = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        self.idx2word = [w for w, _ in vocab]
        self.word2idx = {w: i for i, w in enumerate(self.idx2word)}
        self.unigram = np.array([c for _, c in vocab], dtype=np.int64)

        bigrams: dict[int, dict[int, int]] = {}
        ids = np.fromiter((self.word2idx[w] for w in words), dtype=np.int64, count=len(words))
        if len(ids) > 1:
            left, right = ids[:-1], ids[1:]
            # np.unique по парам: быстрее, чем 500 тысяч dict-обновлений
            keys = left * len(self.idx2word) + right
            uniq, cnts = np.unique(keys, return_counts=True)
            for key, cnt in zip(uniq.tolist(), cnts.tolist()):
                v, w = divmod(key, len(self.idx2word))
                bigrams.setdefault(v, {})[w] = cnt
        self.bigrams = bigrams
        return self

    # --- доступ к числам ---------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return len(self.idx2word)

    def count(self, v: str) -> int:
        i = self.word2idx.get(v)
        return 0 if i is None else int(self.unigram[i])

    def prob(self, v: str, w: str) -> float:
        """Сглаженная вероятность следующего слова."""
        i = self.word2idx.get(v)
        j = self.word2idx.get(w)
        if i is None or j is None:          # слова вне словаря: равномерно
            return 1.0 / self.vocab_size
        c_v = int(self.unigram[i])
        c_vw = self.bigrams.get(i, {}).get(j, 0)
        return (c_vw + self.alpha) / (c_v + self.alpha * self.vocab_size)

    def logprob(self, words: list[str]) -> float:
        """log P = sum_t log P(w_t | w_{t-1}), первое слово не оценивается."""
        total = 0.0
        for v, w in zip(words[:-1], words[1:]):
            total += math.log(self.prob(v, w))
        return total

    def unseen_pairs(self, words: list[str]) -> int:
        """Сколько пар подряд не встречалось в обучающей части."""
        n = 0
        for v, w in zip(words[:-1], words[1:]):
            i = self.word2idx.get(v)
            j = self.word2idx.get(w)
            if i is None or j is None or self.bigrams.get(i, {}).get(j, 0) == 0:
                n += 1
        return n

    def perplexity(self, words: list[str]) -> float:
        """exp(-1/N * sum log P), первое слово не оценивается."""
        if len(words) < 2:
            return float("nan")
        lp = self.logprob(words)
        return math.exp(-lp / (len(words) - 1))

    # --- генерация ---------------------------------------------------------

    def next_probs(self, v: str, temperature: float) -> np.ndarray:
        """Распределение следующего слова: p^(1/T) с перенормировкой."""
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        i = self.word2idx.get(v)
        V = self.vocab_size
        counts = np.zeros(V, dtype=np.float64)
        row = self.bigrams.get(i, {}) if i is not None else {}
        if row:
            idxs = np.fromiter(row.keys(), dtype=np.int64, count=len(row))
            counts[idxs] = np.fromiter(row.values(), dtype=np.float64, count=len(row))
        c_v = 0 if i is None else int(self.unigram[i])
        probs = (counts + self.alpha) / (c_v + self.alpha * V)
        probs = probs ** (1.0 / temperature)
        probs /= probs.sum()
        return probs

    def generate(
        self,
        start: str,
        n_words: int = N_GEN_WORDS,
        temperature: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> list[str]:
        rng = np.random.default_rng(SEED) if rng is None else rng
        out = [start]
        for _ in range(n_words - 1):
            probs = self.next_probs(out[-1], temperature)
            nxt = int(rng.choice(self.vocab_size, p=probs))
            out.append(self.idx2word[nxt])
        return out


# ---------------------------------------------------------------------------
# BPE
# ---------------------------------------------------------------------------

class BPE:
    """Классический BPE: буквы + </w>, самая частая пара -> новый символ."""

    def __init__(self, min_word_freq: int = BPE_MIN_FREQ) -> None:
        self.min_word_freq = min_word_freq
        self.merges: list[tuple[str, str]] = []

    @staticmethod
    def _pairs(symbols: tuple[str, ...]):
        return zip(symbols, symbols[1:])

    @staticmethod
    def _merge_all(symbols: tuple[str, ...], a: str, b: str) -> tuple[str, ...]:
        """Слить все вхождения пары (a, b) слева направо."""
        out: list[str] = []
        i = 0
        n = len(symbols)
        while i < n:
            if i + 1 < n and symbols[i] == a and symbols[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        return tuple(out)

    def train(self, word_freqs: dict[str, int], n_merges: int) -> list[tuple[str, str]]:
        """Выучить слияния. Возвращает список пар в порядке обучения."""
        kept = {w: f for w, f in word_freqs.items() if f >= self.min_word_freq}
        words: list[tuple[str, ...]] = [tuple(w) + (END_OF_WORD,) for w in kept]
        freqs: list[int] = list(kept.values())

        pair_counts: dict[tuple[str, str], int] = {}
        pair_where: dict[tuple[str, str], set[int]] = {}
        for idx, syms in enumerate(words):
            f = freqs[idx]
            for p in self._pairs(syms):
                pair_counts[p] = pair_counts.get(p, 0) + f
                bucket = pair_where.get(p)
                if bucket is None:
                    pair_where[p] = {idx}
                else:
                    bucket.add(idx)

        heap = [(-c, p) for p, c in pair_counts.items() if c >= 2]
        heapq.heapify(heap)

        merges: list[tuple[str, str]] = []
        while len(merges) < n_merges and heap:
            negc, pair = heapq.heappop(heap)
            if pair_counts.get(pair, 0) != -negc or -negc < 2:
                continue                       # устаревшая запись в куче
            a, b = pair
            merges.append(pair)

            touched: set[tuple[str, str]] = set()
            for idx in list(pair_where.get(pair, ())):
                syms = words[idx]
                f = freqs[idx]
                for p in self._pairs(syms):     # снять старые счетчики
                    pair_counts[p] -= f
                    bucket = pair_where.get(p)
                    if bucket is not None:
                        bucket.discard(idx)
                new_syms = self._merge_all(syms, a, b)
                words[idx] = new_syms
                for p in self._pairs(new_syms):  # начислить новые
                    pair_counts[p] = pair_counts.get(p, 0) + f
                    pair_where.setdefault(p, set()).add(idx)
                    touched.add(p)

            for p in touched:
                c = pair_counts.get(p, 0)
                if c >= 2:
                    heapq.heappush(heap, (-c, p))

        self.merges = merges
        return merges

    # --- применение --------------------------------------------------------

    def ranks(self) -> dict[tuple[str, str], int]:
        return {p: i for i, p in enumerate(self.merges)}

    def encode(self, word: str, ranks: dict[tuple[str, str], int] | None = None) -> list[str]:
        """Применить слияния по рангам: каждый раз сливается пара с меньшим номером."""
        ranks = self.ranks() if ranks is None else ranks
        syms = tuple(word) + (END_OF_WORD,)
        while len(syms) > 1:
            best_rank = None
            best_pair = None
            for p in self._pairs(syms):
                r = ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_pair = r, p
            if best_pair is None:
                break
            syms = self._merge_all(syms, best_pair[0], best_pair[1])
        return list(syms)

    def apply_to_corpus(self, word_freqs: dict[str, int]) -> dict:
        """Разбить весь корпус и посчитать статистику сжатия."""
        ranks = self.ranks()
        encoded = {w: self.encode(w, ranks) for w in word_freqs}
        chars = sum(len(w) * f for w, f in word_freqs.items())
        words = sum(word_freqs.values())
        tokens = sum(len(toks) * word_freqs[w] for w, toks in encoded.items())
        return {
            "encoded": encoded,
            "chars": chars,
            "words": words,
            "tokens_bpe": tokens,
            "tokens_per_word": tokens / words,
            "compression_vs_chars": chars / tokens,
        }

    def vocab_size(self, word_freqs: dict[str, int]) -> int:
        """Буквы корпуса + маркер конца слова + выученные слияния."""
        letters = {ch for w in word_freqs for ch in w}
        merged = {a + b for a, b in self.merges}
        return len(letters) + 1 + len(merged)


# ---------------------------------------------------------------------------
# артефакты
# ---------------------------------------------------------------------------

def split_train_val(words: list[str]) -> tuple[list[str], list[str]]:
    n_val = int(round(len(words) * VAL_FRACTION))
    return words[:-n_val], words[-n_val:]


def build_generation(model: BigramLM) -> list[dict]:
    """По одному образцу на каждую пару (температура, стартовое слово).

    Каждый образец получает свой seed: с общим seed'ом цепь Маркова при T>=1
    быстро сходится к одному и тому же «руслу», и все образцы становятся
    почти одинаковыми.
    """
    out = []
    seed = SEED
    for temperature in GEN_TEMPERATURES:
        for start in GEN_STARTS:
            rng = np.random.default_rng(seed)
            text = model.generate(start, N_GEN_WORDS, temperature, rng)
            seed += 1
            out.append(
                {
                    "temperature": temperature,
                    "start": start,
                    "text": " ".join(text),
                }
            )
    return out


def pick_sentence(model: BigramLM, val: list[str]) -> list[str]:
    """Первое окно из val, где каждое слово встречалось в обучении >= 10 раз.

    Иначе в окне оказываются слова, для которых биграмма не оценивается
    никак, и сравнение правдоподобия с перестановкой теряет смысл.
    """
    n = N_SENTENCE_WORDS
    for i in range(0, len(val) - n, SENTENCE_STRIDE):
        window = val[i : i + n]
        if all(model.count(w) >= 10 for w in window):
            return window
    return val[:n]


def build_likelihood(model: BigramLM, val: list[str]) -> dict:
    sentence = pick_sentence(model, val)
    rng = np.random.default_rng(SEED)

    # распределение правдоподобия перестановок: одного случайного перемешивания
    # мало (часть перестановок оказывается правдоподобнее исходного предложения),
    # поэтому в артефакт идет медианная перестановка, а разброс — рядом
    shuffled = []
    for _ in range(N_SHUFFLES):
        candidate = sentence[:]
        rng.shuffle(candidate)
        shuffled.append((model.logprob(candidate), candidate))
    shuffled.sort(key=lambda item: item[0])

    sentence_lp = model.logprob(sentence)
    median_lp, median_words = shuffled[len(shuffled) // 2]
    scores = [lp for lp, _ in shuffled]
    return {
        "sentence": " ".join(sentence),
        "shuffled": " ".join(median_words),
        "alpha": ALPHA,
        "logprob_sentence": sentence_lp,
        "logprob_shuffled": median_lp,
        "unseen_pairs_in_sentence": model.unseen_pairs(sentence),
        # ниже — не по контракту, а для раздела README про разброс перестановок
        "shuffles": N_SHUFFLES,
        "logprob_shuffled_mean": float(np.mean(scores)),
        "logprob_shuffled_std": float(np.std(scores)),
        "shuffled_worse_than_sentence": sum(s < sentence_lp for s in scores),
    }


def build_bigram_artifact(words: list[str]) -> dict:
    train, val = split_train_val(words)

    counts = collections.Counter(train)
    top20 = [
        [w, c] for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
    ]

    model = BigramLM(alpha=ALPHA).fit(train)

    perplexity = {}
    for alpha in PERPLEXITY_ALPHAS:
        model.alpha = alpha
        key = "1" if alpha == 1.0 else str(alpha)
        perplexity[key] = model.perplexity(val)

    model.alpha = ALPHA
    likelihood = build_likelihood(model, val)
    generation = build_generation(model)

    return {
        "corpus": CORPUS_URL,
        "words": len(words),
        "train_words": len(train),
        "val_words": len(val),
        "vocab_size": model.vocab_size,
        "top20": top20,
        "perplexity": perplexity,
        "likelihood": likelihood,
        "generation": generation,
    }


def build_bpe_artifact(words: list[str], fast: bool) -> dict:
    word_freqs = dict(collections.Counter(words))
    n_merges = BPE_MERGES_FAST if fast else BPE_MERGES_FULL

    bpe = BPE()
    bpe.train(word_freqs, n_merges)
    applied = bpe.apply_to_corpus(word_freqs)
    encoded = applied.pop("encoded")

    examples = {w: encoded[w] for w in BPE_EXAMPLE_WORDS if w in encoded}

    # тест читает bpe["examples"], таблица контракта кладет examples внутрь stats:
    # пишем в оба места, словарь маленький
    return {
        "num_merges": len(bpe.merges),
        "vocab_size": bpe.vocab_size(word_freqs),
        "merges": [[a, b] for a, b in bpe.merges],
        "examples": examples,
        "stats": dict(applied, examples=examples),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Работа 1: счетчики + BPE")
    parser.add_argument("--fast", action="store_true", help="быстрый прогон для CI")
    args = parser.parse_args(argv)

    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    print("[1/2] корпус ...", flush=True)
    words = load_words()
    print(f"      слов: {len(words)}, словарь: {len(set(words))}", flush=True)

    print("      биграммы, перплексии, генерация ...", flush=True)
    bigram = build_bigram_artifact(words)
    (ARTIFACTS / "bigram.json").write_text(
        json.dumps(bigram, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "      perplexity: "
        + ", ".join(f"a={a}: {p:.2f}" for a, p in bigram["perplexity"].items()),
        flush=True,
    )

    print(f"[2/2] BPE ({'fast' if args.fast else 'full'}) ...", flush=True)
    bpe_artifact = build_bpe_artifact(words, args.fast)
    (ARTIFACTS / "bpe.json").write_text(
        json.dumps(bpe_artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    st = bpe_artifact["stats"]
    print(
        f"      merges: {bpe_artifact['num_merges']}, "
        f"tokens/word: {st['tokens_per_word']:.3f}, "
        f"chars/tokens: {st['compression_vs_chars']:.3f}",
        flush=True,
    )
    print("готово: artifacts/bigram.json, artifacts/bpe.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())