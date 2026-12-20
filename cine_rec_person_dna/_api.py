"""The layer API types, taken from cre when it has them.

cre's plugin seam (``cine_rec_engine.layers.api``) is not released yet.
Until it is, these local copies have the same fields, so the layer is
written against the final shape and the import below switches over by
itself once cre ships it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping, Optional, Tuple, Union

MediaKey = Tuple[int, str]

try:  # pragma: no cover - only once cre has the seam
    from cine_rec_engine.layers.api import (  # type: ignore
        API_VERSION,
        EmbeddingSpace,
        Entity,
        FeatureSpec,
        Job,
        Migration,
        Recalled,
    )
    FROM_ENGINE = True
except Exception:
    FROM_ENGINE = False
    API_VERSION = 1

    @dataclass(frozen=True)
    class FeatureSpec:
        name: str
        label: str
        default_weight: float
        boring: bool = False
        lo: float = -1.0
        hi: float = 1.0

    @dataclass(frozen=True)
    class Recalled:
        key: MediaKey
        score: Optional[float] = None

    @dataclass(frozen=True)
    class EmbeddingSpace:
        key: str
        column: str
        table: str = "tmdb_media"
        key_columns: Tuple[str, str] = ("id", "media_type")
        cosine_weight: Optional[float] = 10.0
        dim: Optional[int] = None

    @dataclass(frozen=True)
    class Migration:
        id: str
        sql: Union[str, Callable[[Any], Awaitable[None]]]

    @dataclass(frozen=True)
    class Entity:
        key: MediaKey
        info: Mapping[str, Any] = field(default_factory=dict)
        ext: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
        via: Optional[str] = None

    @dataclass(frozen=True)
    class Job:
        name: str
        run: Callable[..., Awaitable[Any]]
        depends_on: Tuple[str, ...] = ()
