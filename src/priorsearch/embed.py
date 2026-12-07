"""Encoders. Heavy imports stay inside the function so the package loads without torch.

`model = "hash"` gives a tiny deterministic bag-of-words encoder with no model download. It is
for tests and quick demos only: it matches shared words, not meaning.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from priorsearch.settings import Settings

EMBED_BATCH = 32
HASH_MODEL = "hash"
HASH_DIM = 256
_WORD = re.compile(r"\w+", re.UNICODE)


def hash_encode(texts: Sequence[str], max_tokens: int) -> np.ndarray:
    """Hashed bag of words, L2-normalized. Not semantic."""
    rows = np.zeros((len(texts), HASH_DIM), np.float32)
    for i, text in enumerate(texts):
        for word in _WORD.findall(text.casefold())[:max_tokens]:
            slot = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest(), "big") % HASH_DIM
            rows[i, slot] += 1.0
        norm = np.linalg.norm(rows[i])
        if norm:
            rows[i] /= norm
    return rows


def use_model_cache(settings: Settings) -> None:
    """Point Hugging Face at the configured cache before anything imports huggingface_hub, which
    fixes its cache path at import time. Once the model is cached, stay offline (no hub calls)."""
    if settings.model_cache:
        cache = (settings.root / settings.model_cache).resolve()
        os.environ["HF_HOME"] = str(cache)
    else:
        cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    if (cache / "hub" / ("models--" + settings.model.replace("/", "--"))).is_dir():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    else:
        print(
            f"priorsearch: downloading {settings.model} into {cache} (BGE-M3 took 4.3 GB; once only). "
            "Set [model] cache in priorsearch.toml to use another folder.",
            file=sys.stderr,
        )


def load_encoder(settings: Settings, device: str | None = None):
    """Return encode(texts, max_tokens) -> normalized float32 rows. Thread-safe."""
    if settings.model == HASH_MODEL:
        hash_encode.device = "none"  # type: ignore[attr-defined]
        return hash_encode
    use_model_cache(settings)
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "the embedding model needs the optional dependencies: pip install 'priorsearch[model]'"
        ) from error
    wanted = device or settings.device
    if wanted == "auto":
        wanted = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = SentenceTransformer(settings.model, device=wanted)
    lock = threading.Lock()

    def encode(texts: Sequence[str], max_tokens: int) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), np.float32)
        with lock:
            model.max_seq_length = max_tokens
            vectors = model.encode(list(texts), batch_size=EMBED_BATCH, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)

    encode.device = wanted  # type: ignore[attr-defined]
    return encode
