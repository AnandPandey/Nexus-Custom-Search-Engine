"""Turns text into vectors whose angle reflects meaning, with a small local model.

The model is BGE-small (Xiao et al., 2023), a 12-layer BERT encoder, run on the CPU by
ONNX Runtime. Nothing is sent anywhere: `nexus model` downloads it once. Without the
model Nexus works as a pure word search engine.
"""

import hashlib
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime
import requests

MODEL = "bge-small-en-v1.5-q8"
DIMENSIONS = 384
_BASE = (
    "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/"
    "ea104dacec62c0de699686887e3f920caeb4f3e3/"
)
# Pinned revision and contents: a changed file is refused.
FILES = {
    "model.onnx": (
        _BASE + "onnx/model_quantized.onnx",
        "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
    ),
    "vocab.txt": (
        _BASE + "vocab.txt",
        "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    ),
}
# The model was trained with this in front of queries, and nothing in front of passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 192
# A word, or any other single visible character. "_" counts as punctuation in BERT.
_PIECES = re.compile(r"[^\W_]+|[^\w\s]|_")
_CJK = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff])")


class WordPiece:
    """The tokenizer BERT was trained with: greedy longest match on a fixed vocabulary."""

    def __init__(self, vocabulary: list[str]):
        self.ids = {token: i for i, token in enumerate(vocabulary)}
        self.unknown = self.ids["[UNK]"]
        self.start, self.end = self.ids["[CLS]"], self.ids["[SEP]"]
        self._word = lru_cache(maxsize=100_000)(self._split)

    def _split(self, word: str) -> tuple[int, ...]:
        pieces, start = [], 0
        while start < len(word):
            prefix = "##" if start else ""
            for end in range(len(word), start, -1):
                if (piece := self.ids.get(prefix + word[start:end])) is not None:
                    break
            else:
                return (self.unknown,)
            pieces.append(piece)
            start = end
        return tuple(pieces)

    def encode(self, text: str, limit: int = MAX_TOKENS) -> list[int]:
        text = unicodedata.normalize("NFD", _CJK.sub(r" \1 ", text).lower())
        text = "".join(c for c in text if unicodedata.category(c) != "Mn")
        ids = [self.start]
        for match in _PIECES.finditer(text):
            word = match.group()
            ids += self._word(word) if len(word) <= 100 else (self.unknown,)
            if len(ids) >= limit - 1:
                break
        return [*ids[: limit - 1], self.end]


class Embedder:
    def __init__(self, directory: Path, threads: int = 0):
        self.tokenizer = WordPiece((directory / "vocab.txt").read_text("utf-8").splitlines())
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads or max(1, (os.cpu_count() or 2) // 2)
        # Idle threads must sleep, not spin: the server shares the machine.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = onnxruntime.InferenceSession(
            directory / "model.onnx", options, providers=["CPUExecutionProvider"]
        )

    def passages(self, texts: list[str], batch: int = 32):
        """One unit vector per text, as a float32 matrix."""
        encoded = [self.tokenizer.encode(text) for text in texts]
        result = np.zeros((len(texts), DIMENSIONS), np.float32)
        # Similar lengths together: padding costs as much as text.
        order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))
        for start in range(0, len(order), batch):
            chosen = order[start : start + batch]
            width = max(len(encoded[i]) for i in chosen)
            ids = np.zeros((len(chosen), width), np.int64)
            mask = np.zeros_like(ids)
            for row, i in enumerate(chosen):
                ids[row, : len(encoded[i])] = encoded[i]
                mask[row, : len(encoded[i])] = 1
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": ids * 0}
            # BGE puts the meaning of the text in the first token, [CLS].
            result[chosen] = self._session.run(None, feed)[0][:, 0]
        return result / np.linalg.norm(result, axis=1, keepdims=True).clip(1e-9)

    def query(self, text: str):
        return self.passages([QUERY_PREFIX + text])[0]


def load(directory: Path, threads: int = 0) -> Embedder | None:
    """The embedder, or None when the model was not downloaded."""
    if not all((directory / name).exists() for name in FILES):
        return None
    return Embedder(directory, threads)


def download(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = directory / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise ValueError(f"{name} does not have the expected checksum")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(response.content)
        temporary.replace(path)
