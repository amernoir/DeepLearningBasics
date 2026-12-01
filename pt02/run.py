#!/usr/bin/env python3
"""Работа 2: свой decoder-only трансформер на BPE из первой работы.

Задание: part-time/assignments/02/README.md.
Корпус и BPE те же, что в работе 1: слияния читаются из pt01/artifacts/bpe.json
(путь переопределяется флагом --bpe), веса модели никуда не пишутся.

Запуск:
    python pt02/run.py          # полный прогон: 2000 шагов
    python pt02/run.py --fast   # быстрый режим для CI: 200 шагов
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS_PATH = HERE / "corpus.txt"
PT01_CORPUS = HERE.parent / "pt01" / "corpus.txt"
DEFAULT_BPE = HERE.parent / "pt01" / "artifacts" / "bpe.json"

CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)

WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
END_OF_WORD = "</w>"

SEED = 42
VAL_FRACTION = 0.10

# BPE из первой работы: в полном прогоне берем 1500 слияний (словарь ~1.5k),
# в быстром хватает 250 — требование контракта >= 200
BPE_MERGES_FULL = 1500
BPE_MERGES_FAST = 250

PROMPT = "князь андрей"
SAMPLE_TEMPERATURE = 0.8
N_SAMPLE_TOKENS = 60
N_GENERATION_TOKENS = 80
N_GENERATION_TOKENS_FAST = 40
N_EVAL_WORDS = 2000
N_EVAL_WORDS_FAST = 300
BIGRAM_ALPHA = 0.01
N_VAL_WINDOWS = 20

# на 6 потоках эта сеть вдвое быстрее, чем на всех ядрах: матрицы мелкие,
# синхронизация дороже счета
DEFAULT_THREADS = 6
@dataclass(frozen=True)
class Config:
    vocab_size: int
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    context: int = 128
    steps: int = 2000
    batch: int = 32
    lr: float = 1e-3
    seed: int = SEED
    warmup: int = 100
    min_lr_frac: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 100


def fast_config(full: Config) -> Config:
    """Быстрый режим: 200 шагов, батч 16 — как в контракте для CI."""
    return Config(
        vocab_size=full.vocab_size,
        d_model=full.d_model,
        n_layers=full.n_layers,
        n_heads=full.n_heads,
        d_ff=full.d_ff,
        context=full.context,
        steps=200,
        batch=16,
        lr=full.lr,
        seed=full.seed,
        warmup=20,
        min_lr_frac=full.min_lr_frac,
        grad_clip=full.grad_clip,
        eval_every=25,
    )


# ---------------------------------------------------------------------------
# корпус и токенизатор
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


def corpus_path() -> Path:
    """Корпус из папки работы 2, иначе из работы 1, иначе скачать."""
    for candidate in (CORPUS_PATH, PT01_CORPUS):
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return download_corpus()


def tokenize(text: str) -> list[str]:
    """Слова регуляркой из задания; знаки препинания выбрасываются."""
    return WORD_RE.findall(text.lower().replace("ё", "е"))


def load_corpus() -> list[str]:
    return tokenize(corpus_path().read_text(encoding="utf-8"))


def split_train_val(words: list[str]) -> tuple[list[str], list[str]]:
    n_val = int(round(len(words) * VAL_FRACTION))
    return words[:-n_val], words[-n_val:]


def load_merges(path: Path, limit: int) -> list[tuple[str, str]]:
    if not path.exists():
        raise SystemExit(f"нет файла {path}: сначала запустите python pt01/run.py")
    data = json.loads(path.read_text(encoding="utf-8"))
    merges = [(a, b) for a, b in data["merges"]]
    return merges[:limit]


def merge_all(symbols: tuple[str, ...], a: str, b: str) -> tuple[str, ...]:
    """Слить все вхождения пары (a, b) слева направо."""
    out: list[str] = []
    i, n = 0, len(symbols)
    while i < n:
        if i + 1 < n and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


class Tokenizer:
    """BPE по списку слияний из работы 1: на каждом шаге пара с меньшим рангом."""

    def __init__(self, merges: list[tuple[str, str]], words: list[str] | None = None) -> None:
        self.merges = merges
        self.ranks = {pair: i for i, pair in enumerate(merges)}

        # буквы берем из корпуса: в слияния попадают не все (например, «ъ»),
        # а слово должно кодироваться всегда
        chars: set[str] = set()
        for word in words or ():
            chars.update(word)
        for a, b in merges:
            chars.update(a)
            chars.update(b)
        pieces = sorted(s for s in chars if len(s) == 1)
        pieces.append(END_OF_WORD)
        seen = set(pieces)
        for a, b in merges:
            merged = a + b
            if merged not in seen:
                seen.add(merged)
                pieces.append(merged)
        self.itos = pieces
        self.stoi = {s: i for i, s in enumerate(pieces)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, word: str) -> list[int]:
        syms = tuple(word) + (END_OF_WORD,)
        while len(syms) > 1:
            best_rank, best_pair = None, None
            for pair in zip(syms, syms[1:]):
                rank = self.ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            syms = merge_all(syms, best_pair[0], best_pair[1])
        return [self.stoi[s] for s in syms]

    def encode_words(self, words: list[str]) -> list[int]:
        out: list[int] = []
        for word in words:
            out.extend(self.encode(word))
        return out

    def encode_prompt(self, prompt: str) -> list[int]:
        return self.encode_words(tokenize(prompt))

    def decode(self, ids: list[int]) -> str:
        text = "".join(self.itos[i] for i in ids)
        return text.replace(END_OF_WORD, " ").strip()


# ---------------------------------------------------------------------------
# модель: декодер из первой пары, внимание написано руками
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """q, k, v, оценки, маска, softmax, взвешенная сумма, склейка голов.

    nn.MultiheadAttention, nn.TransformerEncoderLayer и
    scaled_dot_product_attention не используются — так требует задание.
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model должен делиться на n_heads")
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        mask = torch.tril(torch.ones(cfg.context, cfg.context, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.context, cfg.context))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, width = x.shape
        q, k, v = self.qkv(x).split(width, dim=2)
        shape = (batch, time, self.n_heads, self.d_head)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~self.mask[:, :, :time, :time], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch, time, width)
        return self.proj(out)


class Block(nn.Module):
    """Pre-LN: x = x + attn(ln(x)), затем x = x + mlp(ln(x))."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    """Эмбеддинги токенов и позиций, блоки, линейный слой в словарь."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.context = cfg.context
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        batch, time = idx.shape
        pos = torch.arange(time, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)[None, :, :]
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss


# ---------------------------------------------------------------------------
# батчи, расписание, обучение
# ---------------------------------------------------------------------------

def random_offsets(n: int, stream_len: int, context: int, gen: torch.Generator) -> torch.Tensor:
    high = stream_len - context - 1
    return torch.randint(0, high, (n,), generator=gen)


def make_windows(stream: torch.Tensor, offsets: torch.Tensor, context: int):
    """x — окно, y — то же окно, сдвинутое на токен вправо."""
    idx = offsets[:, None] + torch.arange(context + 1)
    windows = stream[idx]
    return windows[:, :context], windows[:, 1 : context + 1]


def lr_at(step: int, cfg: Config) -> float:
    """Разогрев, затем косинус до min_lr_frac от исходного шага."""
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * (cfg.min_lr_frac + (1.0 - cfg.min_lr_frac) * cosine)


@torch.no_grad()
def eval_loss(model: TinyGPT, x: torch.Tensor, y: torch.Tensor) -> float:
    was_training = model.training
    model.eval()
    _, loss = model(x, y)
    model.train(was_training)
    return float(loss)


@torch.no_grad()
def generate(
    model: TinyGPT,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float | None = None,
    seed: int = SEED,
) -> list[int]:
    """Генерация руками: логиты последней позиции, температура, top-p, multinomial."""
    was_training = model.training
    model.eval()
    idx = torch.tensor([tokenizer.encode_prompt(prompt)], dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    new_ids: list[int] = []

    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -model.context :])
        logits = logits[:, -1, :]
        if temperature <= 0:
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            if top_p is not None:
                probs = nucleus(probs, top_p)
            nxt = torch.multinomial(probs, num_samples=1, generator=gen)
        new_ids.append(int(nxt.item()))
        idx = torch.cat([idx, nxt], dim=1)

    model.train(was_training)
    return new_ids


def nucleus(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Оставить наименьший набор токенов с суммой вероятностей не меньше top_p."""
    sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
    cumulative = sorted_probs.cumsum(dim=-1)
    keep = cumulative <= top_p
    keep[..., 1:] = keep[..., :-1].clone()   # токен, на котором сумма перешла p
    keep[..., 0] = True                      # хотя бы один токен остается всегда
    filtered = torch.zeros_like(probs).scatter(1, sorted_idx, sorted_probs * keep)
    return filtered / filtered.sum(dim=-1, keepdim=True)


def generate_text(model: TinyGPT, tokenizer: Tokenizer, prompt: str, n: int,
                  temperature: float, seed: int = SEED) -> tuple[list[int], str]:
    """Как в samples.json: текст образца начинается с затравки."""
    prompt_ids = tokenizer.encode_prompt(prompt)
    ids = generate(model, tokenizer, prompt, n, temperature, seed=seed)
    return ids, tokenizer.decode(prompt_ids + ids)


def first_repeat(ids: list[int], n: int = 4) -> int | None:
    """Позиция первой четверки токенов, которая уже встречалась раньше."""
    seen: set[tuple[int, ...]] = set()
    for i in range(n, len(ids) + 1):
        gram = tuple(ids[i - n : i])
        if gram in seen:
            return i - n
        seen.add(gram)
    return None


def train_model(
    cfg: Config,
    train_stream: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    sample_steps: set[int],
    tokenizer: Tokenizer,
    log=print,
):
    """Обучение с кривой шаг/лосс и образцами в контрольных точках."""
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(min(DEFAULT_THREADS, os.cpu_count() or 1))
    batch_gen = torch.Generator().manual_seed(cfg.seed)

    model = TinyGPT(cfg)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.01
    )

    probe = random_offsets(cfg.batch, len(train_stream), cfg.context, batch_gen)
    probe_x, probe_y = make_windows(train_stream, probe, cfg.context)

    curve = [
        {
            "step": 0,
            "train_loss": eval_loss(model, probe_x, probe_y),
            "val_loss": eval_loss(model, val_x, val_y),
        }
    ]
    samples: list[dict] = []
    if 0 in sample_steps:
        _, text = generate_text(
            model, tokenizer, PROMPT, N_SAMPLE_TOKENS, SAMPLE_TEMPERATURE, seed=cfg.seed
        )
        samples.append({"step": 0, "text": text})
    log(f"      шаг 0: train {curve[0]['train_loss']:.3f}, val {curve[0]['val_loss']:.3f}", flush=True)

    eval_every = cfg.eval_every
    interval: list[float] = []
    started = time.time()

    for step in range(1, cfg.steps + 1):
        offsets = random_offsets(cfg.batch, len(train_stream), cfg.context, batch_gen)
        x, y = make_windows(train_stream, offsets, cfg.context)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        for group in opt.param_groups:
            group["lr"] = lr_at(step - 1, cfg)
        opt.step()
        interval.append(loss.item())

        if step in sample_steps:
            _, text = generate_text(
                model, tokenizer, PROMPT, N_SAMPLE_TOKENS, SAMPLE_TEMPERATURE, seed=cfg.seed
            )
            samples.append({"step": step, "text": text})

        if step % eval_every == 0 or step == cfg.steps:
            row = {
                "step": step,
                "train_loss": sum(interval) / len(interval),
                "val_loss": eval_loss(model, val_x, val_y),
            }
            curve.append(row)
            interval.clear()
            log(
                f"      шаг {step:4d}: train {row['train_loss']:.3f}, "
                f"val {row['val_loss']:.3f}, {step / (time.time() - started):.1f} шаг/с",
                flush=True,
            )

    return model, curve, samples, time.time() - started


# ---------------------------------------------------------------------------
# оценка: биграммы из работы 1 против трансформера
# ---------------------------------------------------------------------------

class BigramLM:
    """P(w | v) = (c(v, w) + a) / (c(v) + a * V) — та же модель, что в работе 1."""

    def __init__(self, alpha: float = BIGRAM_ALPHA) -> None:
        self.alpha = float(alpha)
        self.unigram: collections.Counter = collections.Counter()
        self.bigram: collections.Counter = collections.Counter()
        self.vocab_size = 0

    def fit(self, words: list[str]) -> "BigramLM":
        self.unigram = collections.Counter(words)
        self.bigram = collections.Counter(zip(words, words[1:]))
        self.vocab_size = len(self.unigram)
        return self

    def prob(self, v: str, w: str) -> float:
        # для слова вне словаря числитель и знаменатель дают 1/V, отдельный
        # случай не нужен
        c_v = self.unigram.get(v, 0)
        c_vw = self.bigram.get((v, w), 0)
        return (c_vw + self.alpha) / (c_v + self.alpha * self.vocab_size)

    def nats(self, words: list[str]) -> float:
        return sum(-math.log(self.prob(v, w)) for v, w in zip(words[:-1], words[1:]))


@torch.no_grad()
def tiny_nats(model: TinyGPT, ids: list[int], vocab_size: int) -> float:
    """Сумма -log p по всем токенам потока, кроме первого, окнами по context."""
    was_training = model.training
    model.eval()
    data = torch.tensor(ids, dtype=torch.long)
    tokens = len(ids) - 1
    total = 0.0
    i = 0
    while i < tokens:
        take = min(model.context, tokens - i)
        x = data[i : i + take][None, :]
        y = data[i + 1 : i + take + 1][None, :]
        logits, _ = model(x)
        total += float(
            F.cross_entropy(
                logits.reshape(-1, vocab_size), y.reshape(-1), reduction="sum"
            )
        )
        i += take
    model.train(was_training)
    return total


def metrics(nats_total: float, tokens: int, words: int) -> dict:
    """Общая мера: натсы на слово и перплексия на слово."""
    per_word = nats_total / words
    return {
        "tokens": tokens,
        "nats_total": nats_total,
        "nats_per_word": per_word,
        "ppl_per_word": math.exp(per_word),
    }


def evaluate(
    model: TinyGPT,
    tokenizer: Tokenizer,
    train_words: list[str],
    val_words: list[str],
) -> dict:
    """Сравнение с биграммами из работы 1 на одних и тех же словах."""
    words = len(val_words)
    val_ids = tokenizer.encode_words(val_words)

    bigram = BigramLM().fit(train_words)
    bigram_block = metrics(bigram.nats(val_words), len(val_words) - 1, words)
    bigram_block["alpha"] = BIGRAM_ALPHA

    tiny_block = metrics(
        tiny_nats(model, val_ids, tokenizer.vocab_size), len(val_ids) - 1, words
    )

    return {"words": words, "bigram": bigram_block, "tiny": tiny_block}


# ---------------------------------------------------------------------------
# артефакты и точка входа
# ---------------------------------------------------------------------------

def write_json(path: Path, payload) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_curve(path: Path, curve: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["step", "train_loss", "val_loss"])
        for row in curve:
            writer.writerow(
                [row["step"], f"{row['train_loss']:.6f}", f"{row['val_loss']:.6f}"]
            )


def generation_artifact(model: TinyGPT, tokenizer: Tokenizer, n_tokens: int) -> dict:
    """Четыре режима генерации из задания."""
    modes = [
        ("greedy", 0.0, None),
        ("t0.7", 0.7, None),
        ("t1.5", 1.5, None),
        ("top_p0.9", 1.0, 0.9),
    ]
    runs = []
    for index, (name, temperature, top_p) in enumerate(modes):
        ids = generate(
            model, tokenizer, PROMPT, n_tokens, temperature, top_p, seed=SEED + index
        )
        run = {
            "name": name,
            "temperature": temperature,
            "top_p": top_p,
            "text": tokenizer.decode(ids),
            "ids": ids,
            "n_tokens": len(ids),
        }
        if temperature <= 0:
            # у жадного режима интересна точка, с которой он зациклился
            run["loop_start"] = first_repeat(ids)
        runs.append(run)
    return {
        "model": "tiny",
        "prompt": PROMPT,
        "max_new_tokens": n_tokens,
        "runs": runs,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Работа 2: свой трансформер на BPE")
    parser.add_argument("--fast", action="store_true", help="быстрый прогон для CI")
    parser.add_argument(
        "--bpe", type=Path, default=DEFAULT_BPE, help="bpe.json из первой работы"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.time()

    print("[1/5] корпус и BPE ...", flush=True)
    words = load_corpus()
    train_words, val_words = split_train_val(words)
    limit = BPE_MERGES_FAST if args.fast else BPE_MERGES_FULL
    tokenizer = Tokenizer(load_merges(args.bpe, limit), words)
    print(
        f"      слов {len(words)} (обучение {len(train_words)}, "
        f"валидация {len(val_words)}), слияний {len(tokenizer.merges)}, "
        f"словарь {tokenizer.vocab_size}",
        flush=True,
    )

    cfg = Config(vocab_size=tokenizer.vocab_size)
    if args.fast:
        cfg = fast_config(cfg)

    print("[2/5] токенизация потока ...", flush=True)
    train_stream = torch.tensor(tokenizer.encode_words(train_words), dtype=torch.long)
    val_stream = torch.tensor(tokenizer.encode_words(val_words), dtype=torch.long)
    span = len(val_stream) - cfg.context - 2
    val_offsets = torch.linspace(0, max(0, span), N_VAL_WINDOWS).long()
    val_x, val_y = make_windows(val_stream, val_offsets, cfg.context)
    print(
        f"      токенов: обучение {len(train_stream)}, валидация {len(val_stream)}",
        flush=True,
    )

    sample_steps = {0, 50, 100, cfg.steps} if args.fast else {0, 100, 500, cfg.steps}

    print(f"[3/5] обучение ({cfg.steps} шагов) ...", flush=True)
    model, curve, samples, elapsed = train_model(
        cfg, train_stream, val_x, val_y, sample_steps, tokenizer
    )
    print(
        f"      параметров {model.n_params()}, обучение {elapsed / 60:.1f} мин",
        flush=True,
    )

    print("[4/5] оценка на отложенных словах ...", flush=True)
    n_eval = N_EVAL_WORDS_FAST if args.fast else N_EVAL_WORDS
    evaluation = evaluate(model, tokenizer, train_words, val_words[:n_eval])
    print(
        f"      натсов на слово: биграммы {evaluation['bigram']['nats_per_word']:.3f}, "
        f"трансформер {evaluation['tiny']['nats_per_word']:.3f}",
        flush=True,
    )

    print("[5/5] генерация ...", flush=True)
    n_gen = N_GENERATION_TOKENS_FAST if args.fast else N_GENERATION_TOKENS
    generation = generation_artifact(model, tokenizer, n_gen)

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    config = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": cfg.d_model,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "d_ff": cfg.d_ff,
        "context": cfg.context,
        "steps": cfg.steps,
        "batch": cfg.batch,
        "lr": cfg.lr,
        "seed": cfg.seed,
        "n_params": model.n_params(),
        "train_tokens": len(train_stream),
        "val_tokens": len(val_stream),
        "train_minutes": elapsed / 60.0,
        "device": "cpu",
        "bpe_merges": len(tokenizer.merges),
    }

    write_json(ARTIFACTS / "tiny_config.json", config)
    write_curve(ARTIFACTS / "train_curve.csv", curve)
    write_json(
        ARTIFACTS / "samples.json",
        {"prompt": PROMPT, "temperature": SAMPLE_TEMPERATURE, "samples": samples},
    )
    write_json(ARTIFACTS / "generation.json", generation)
    write_json(ARTIFACTS / "eval.json", evaluation)

    print(
        f"готово за {(time.time() - started) / 60:.1f} мин: artifacts/"
        "tiny_config.json, train_curve.csv, samples.json, generation.json, eval.json",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())