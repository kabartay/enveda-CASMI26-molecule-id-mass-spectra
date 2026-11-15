"""Structure-disjoint validation folds.

A structure's fold is a stable hash of its InChIKey14, so every spectrum of a structure, from any
library, lands in the same fold, and folds need no stored file and no full pass over the data.
"""

from __future__ import annotations

import hashlib

N_FOLDS = 5


def fold_of(ik14: str, n_folds: int = N_FOLDS, salt: str = "casmi26") -> int:
    """Fold index in ``[0, n_folds)`` for a structure key."""
    digest = hashlib.blake2b(f"{salt}:{ik14}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % n_folds
