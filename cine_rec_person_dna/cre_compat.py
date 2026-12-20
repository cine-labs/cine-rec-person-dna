"""Use person_dna in cre TODAY, before the layer seam exists.

cre already treats any vector column on tmdb_movies/tmdb_tv as an
embedding space once it is in ``model_spaces.REC_MODELS``. After

    person-dna build --dsn $DSN --write-db --embedding-column embedding_crew

the title DNA is such a column. Registering it is one dict entry:

    from cine_rec_person_dna.cre_compat import register_space
    register_space()          # before RecommendationService.initialize()

Then ``model="crew"`` (or ``/set_model crew``) makes KNN recall and the
cosine feature run on "who made it" instead of "what the overview says".
This touches nothing in cre's code; it is the same mutation as adding
the entry to model_spaces.py by hand.
"""

from __future__ import annotations

from typing import Optional


def register_space(name: str = "crew", column: str = "embedding_crew",
                   cosine_weight: Optional[float] = 10.0) -> dict:
    from cine_rec_engine import model_spaces  # type: ignore

    spec = {"column": column, "cosine_weight": cosine_weight}
    model_spaces.REC_MODELS[name] = spec
    return spec
