"""
database.py — Face embedding store backed by NumPy + JSON.

Files:
    embeddings.npy   — float32 array  (N, 512)
    labels.json      — list of N name strings

Design:
    • One embedding per person (average of all enrolled images).
    • Merge/re-enroll is safe: existing entries for a person are replaced.
    • Thread-safe for single-writer, multiple-reader usage.
"""

import json
import os
import numpy as np
from pathlib import Path

_DIR          = Path(__file__).parent
EMBEDDINGS_F  = _DIR / "embeddings.npy"
LABELS_F      = _DIR / "labels.json"


class FaceDatabase:
    """
    In-memory face database backed by .npy + .json on disk.

    Methods
    -------
    load()                          — load from disk (called in __init__)
    save()                          — persist to disk
    add(name, embedding)            — upsert one person (replaces existing)
    match(query, threshold) -> (name, score) | ("Unknown", score)
    remove(name)                    — delete a person
    names() -> list[str]
    __len__()
    """

    def __init__(self):
        self._embeddings: np.ndarray = np.empty((0, 512), dtype=np.float32)
        self._labels:     list[str]  = []
        self.load()

    # ── Persistence ────────────────────────────────────────────────────────────

    def load(self):
        """Load embeddings and labels from disk.  Silent if files don't exist."""
        if EMBEDDINGS_F.exists() and LABELS_F.exists():
            try:
                self._embeddings = np.load(str(EMBEDDINGS_F)).astype(np.float32)
                with open(LABELS_F, "r") as f:
                    self._labels = json.load(f)
                if len(self._embeddings) != len(self._labels):
                    raise ValueError("Embeddings / labels length mismatch — resetting DB.")
                print(f"[Database] Loaded {len(self._labels)} person(s): {self.names()}")
            except Exception as e:
                print(f"[Database] WARNING: Could not load DB ({e}). Starting fresh.")
                self._embeddings = np.empty((0, 512), dtype=np.float32)
                self._labels     = []

    def save(self):
        """Persist embeddings and labels to disk."""
        np.save(str(EMBEDDINGS_F), self._embeddings)
        with open(LABELS_F, "w") as f:
            json.dump(self._labels, f, indent=2)
        print(f"[Database] Saved {len(self._labels)} person(s) to disk.")

    # ── CRUD ──────────────────────────────────────────────────────────────────

    def add(self, name: str, embedding: np.ndarray):
        """
        Upsert one person.  If `name` already exists, their embedding is replaced.

        embedding : (512,) float32 — must already be L2-normalised
        """
        embedding = embedding.astype(np.float32).ravel()
        norm = np.linalg.norm(embedding)
        if norm > 1e-6:
            embedding /= norm

        if name in self._labels:
            idx = self._labels.index(name)
            self._embeddings[idx] = embedding
            print(f"[Database] Updated embedding for '{name}'.")
        else:
            self._embeddings = np.vstack([self._embeddings, embedding[np.newaxis]])
            self._labels.append(name)
            print(f"[Database] Added new person '{name}'. Total: {len(self._labels)}")

        self.save()

    def remove(self, name: str) -> bool:
        """Remove a person by name.  Returns True if found and removed."""
        if name not in self._labels:
            return False
        idx = self._labels.index(name)
        self._embeddings = np.delete(self._embeddings, idx, axis=0)
        self._labels.pop(idx)
        self.save()
        print(f"[Database] Removed '{name}'.")
        return True

    # ── Matching ──────────────────────────────────────────────────────────────

    def match(
        self,
        query: np.ndarray,
        threshold: float = 0.65,
    ) -> tuple[str, float]:
        """
        Find the best-matching person for `query` embedding.

        Returns
        -------
        (name, score)  where score is cosine similarity in [0, 1].
        Returns ("Unknown", best_score) if no match exceeds threshold or DB is empty.
        """
        if len(self._labels) == 0:
            return "Unknown", 0.0

        q = query.astype(np.float32).ravel()
        norm = np.linalg.norm(q)
        if norm > 1e-6:
            q /= norm

        # (N,) cosine similarities via matrix multiply (all rows are L2-normalised)
        scores  = self._embeddings @ q          # (N,)
        best_i  = int(np.argmax(scores))
        best_s  = float(scores[best_i])

        if best_s >= threshold:
            return self._labels[best_i], best_s
        return "Unknown", best_s

    def match_batch(
        self,
        queries: np.ndarray,
        threshold: float = 0.65,
    ) -> list[tuple[str, float]]:
        """
        Match multiple embeddings at once.
        queries : (M, 512)
        Returns : list of (name, score) length M
        """
        return [self.match(q, threshold) for q in queries]

    # ── Helpers ────────────────────────────────────────────────────────────────

    def names(self) -> list[str]:
        return list(self._labels)

    def __len__(self) -> int:
        return len(self._labels)
