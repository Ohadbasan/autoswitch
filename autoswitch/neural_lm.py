"""Pure-NumPy inference engine for the trained PyTorch Character-level GRU Language Models.
Runs in ~0.25ms per word on CPU with ~2 MB RAM and zero PyTorch runtime dependency."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np

PAD_IDX = 0
BOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits)
    shifted = logits - m
    return shifted - np.log(np.sum(np.exp(shifted)))


class NeuralCharLM:
    """Autoregressive Character-level GRU Language Model (weights trained in PyTorch)."""

    def __init__(self, npz_path: Path) -> None:
        data = np.load(npz_path, allow_pickle=False)
        vocab: List[str] = data["vocab"].tolist()
        self.char_to_idx: Dict[str, int] = {ch: i for i, ch in enumerate(vocab)}

        self.emb = data["emb_weight"].astype(np.float32)          # (V, D)
        self.w_ih_t = data["gru_weight_ih"].astype(np.float32).T  # (D, 3H)
        self.w_hh_t = data["gru_weight_hh"].astype(np.float32).T  # (H, 3H)
        self.b_ih = data["gru_bias_ih"].astype(np.float32)        # (3H,)
        self.b_hh = data["gru_bias_hh"].astype(np.float32)        # (3H,)
        self.head_w_t = data["head_weight"].astype(np.float32).T  # (H, V)
        self.head_b = data["head_bias"].astype(np.float32)        # (V,)
        self.hidden_dim = self.w_hh_t.shape[0]
        self._score_cached = lru_cache(maxsize=8192)(self._score_uncached)
        self._prefix_cached = lru_cache(maxsize=8192)(self._prefix_uncached)

    def _run_sequence(self, ids: List[int]) -> float:
        H = self.hidden_dim
        h = np.zeros(H, dtype=np.float32)
        total_logp = 0.0

        in_ids = ids[:-1]
        targets = ids[1:]
        xs = self.emb[in_ids]                      # (T, D)
        gis = xs @ self.w_ih_t + self.b_ih         # (T, 3H)

        for t, target_idx in enumerate(targets):
            gi = gis[t]
            gh = h @ self.w_hh_t + self.b_hh
            r = _sigmoid(gi[:H] + gh[:H])
            z = _sigmoid(gi[H : 2 * H] + gh[H : 2 * H])
            n = np.tanh(gi[2 * H :] + r * gh[2 * H :])
            h = (1.0 - z) * n + z * h

            logits = h @ self.head_w_t + self.head_b
            log_probs = _log_softmax(logits)
            total_logp += float(log_probs[target_idx])

        return total_logp / len(targets)

    def _score_uncached(self, text: str) -> float:
        """Return average log-probability per character (including EOS) under this language model.
        Higher (closer to 0) means more natural in this language; e.g. -1.8 vs -7.5."""
        if not text:
            return -20.0
        ids = [BOS_IDX] + [self.char_to_idx.get(ch, UNK_IDX) for ch in text] + [EOS_IDX]
        return self._run_sequence(ids)

    def _prefix_uncached(self, text: str) -> float:
        """Return average autoregressive prefix log-probability (no EOS): P(word starts with text)."""
        if not text:
            return -20.0
        ids = [BOS_IDX] + [self.char_to_idx.get(ch, UNK_IDX) for ch in text]
        return self._run_sequence(ids)

    def mean_log_prob(self, text: str) -> float:
        return self._score_cached(text)

    def prefix_mean_log_prob(self, text: str) -> float:
        return self._prefix_cached(text)
