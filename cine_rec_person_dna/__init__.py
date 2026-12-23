"""person_dna — quality, taste and character profiles for the people
behind every title, as a layer for cine-rec-engine.

    from cine_rec_person_dna import build, load_jsonl
    dna = build(load_jsonl("titles.jsonl.gz"))
    dna.show("Hayao Miyazaki", role="director")
"""

__version__ = "0.1.0"

# First, so a missing cine-rec-engine or a layer API this package was not
# written for stops the import here, with an error that says which.
from . import _api  # noqa: E402,F401

from .build import PersonDNA, build  # noqa: E402
from .catalog import Catalog, Credit, Title  # noqa: E402
from .profiles import Config, Profiles, build_profiles, describe  # noqa: E402
from .sources import load_jsonl, load_postgres  # noqa: E402
from .title_dna import TitleDNA, build_title_dna  # noqa: E402


def __getattr__(name):  # the layer object pulls in the engine-facing code lazily
    if name == "LAYER":
        from .layer import LAYER
        return LAYER
    raise AttributeError(name)


__all__ = [
    "Catalog", "Config", "Credit", "LAYER", "PersonDNA", "Profiles", "Title", "TitleDNA",
    "build", "build_profiles", "build_title_dna", "describe", "load_jsonl", "load_postgres",
]
