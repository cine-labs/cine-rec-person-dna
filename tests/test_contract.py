"""cre's own contract kit (cine_rec_engine.layers.testing) over the layer.

The synthetic run needs nothing: it checks the layer's shape, and skips
what needs the layer's tables. The demo run needs a cre database with
the demo catalog (PERSON_DNA_TEST_DSN, as tests/test_postgres.py): it
builds the profiles into ext_person_dna first, then runs every check,
the migrations, the Enricher, the channel and the feature budget included,
over real titles.
"""

import asyncio
import os

import pytest
import pytest_asyncio

from cine_rec_engine.layers.testing import LayerContract
from cine_rec_person_dna import LAYER

DSN = os.getenv("PERSON_DNA_TEST_DSN")


class TestContractSynthetic(LayerContract):
    layer = LAYER


@pytest.fixture(scope="module")
def built_demo():
    import asyncpg

    from cine_rec_person_dna import build, load_postgres
    from cine_rec_person_dna.store import migrate, write_build

    async def go():
        dna = build(await load_postgres(DSN))
        conn = await asyncpg.connect(DSN)
        try:
            await migrate(conn)
            await write_build(conn, dna)
        finally:
            await conn.close()

    asyncio.run(go())
    return DSN


@pytest.mark.integration
@pytest.mark.skipif(not DSN, reason="PERSON_DNA_TEST_DSN not set")
class TestContractDemo(LayerContract):
    layer = LAYER
    fixtures = "demo"

    @pytest_asyncio.fixture
    async def pool(self, built_demo):
        import asyncpg

        pool = await asyncpg.create_pool(built_demo, min_size=1, max_size=2)
        try:
            yield pool
        finally:
            await pool.close()
