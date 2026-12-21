"""The layer API types, from cre's ``cine_rec_engine.layers.api``.

cine-rec-engine is a required dependency (``>=1.4,<2``), so these come
straight from the engine. There is no fallback: if cre is missing, or
speaks a layer API this package was not written for, importing the
layer fails with an error that says so, instead of running with types
or defaults that no longer match the engine.
"""

from __future__ import annotations

#: The layer API this package is written against. cre raises its
#: ``API_VERSION`` on any breaking change to the contract.
SUPPORTED_API_VERSION = 1

try:
    from cine_rec_engine.layers.api import (
        API_VERSION,
        EmbeddingSpace,
        Entity,
        FeatureSpec,
        Job,
        MediaKey,
        Migration,
        Recalled,
    )
except ImportError as e:
    raise ImportError(
        "cine-rec-person-dna needs cine-rec-engine>=1.4,<2 for its layer API "
        f"(cine_rec_engine.layers.api), and importing it failed: {e}. "
        "Install it with: pip install 'cine-rec-engine>=1.4,<2'"
    ) from e


class LayerApiMismatch(RuntimeError):
    """The installed cine-rec-engine speaks a layer API this package was
    not written for."""


def check_api_version(engine_version: int = API_VERSION) -> None:
    if engine_version != SUPPORTED_API_VERSION:
        raise LayerApiMismatch(
            f"cine-rec-engine speaks layer API {engine_version}, but cine-rec-person-dna "
            f"is written for layer API {SUPPORTED_API_VERSION}. Install a "
            "cine-rec-person-dna release that supports this engine, or pin "
            f"cine-rec-engine to a release with layer API {SUPPORTED_API_VERSION}."
        )


check_api_version()

__all__ = [
    "API_VERSION",
    "SUPPORTED_API_VERSION",
    "EmbeddingSpace",
    "Entity",
    "FeatureSpec",
    "Job",
    "LayerApiMismatch",
    "MediaKey",
    "Migration",
    "Recalled",
    "check_api_version",
]
