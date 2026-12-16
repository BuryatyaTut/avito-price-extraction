"""Offline checks for the RuBERT weights and tokenizer shared by all readers."""

import hashlib
from pathlib import Path

from src.paths import RUBERT

REPOSITORY = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
MODEL = RUBERT
TOKENIZER_BLOB = "9bb4171eb4d2379a4a3ec41c21841823ee229ecc"

# Configuration and vocabulary hashes come from the local pinned checkout.
# The safetensors digest and tokenizer Git blob ID come from the publisher.
SHA256 = {
    "config.json": "adee8b3e344bcb8379f44d0b3577c267d52881341e05d973c43e49974778dfff",
    "vocab.txt": "f056a69b097422652053bf87565c35543e5d81540ca4b7dddd28de4157a969e0",
    "tokenizer_config.json": "74aab51b71a8d116c035464df96c600770f9844696b8965e397b2b1649010686",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "model.safetensors": "26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894",
}


def verify_model() -> Path:
    """Return the model directory only after all six local files match."""
    raw = (MODEL / "tokenizer.json").read_bytes()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
    if blob != TOKENIZER_BLOB:
        raise ValueError(f"Git blob mismatch for tokenizer.json at {REPOSITORY}@{REVISION}")
    for name, expected in SHA256.items():
        with (MODEL / name).open("rb") as src:
            actual = hashlib.file_digest(src, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {name} at {REPOSITORY}@{REVISION}")
    return MODEL


if __name__ == "__main__":
    try:
        verify_model()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Model verification failed: {error}") from None
    print(f"Verified {REPOSITORY}@{REVISION}")
