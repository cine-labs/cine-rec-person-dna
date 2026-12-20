"""Against a real cre database (docs/schema.sql + the demo seed).

    PERSON_DNA_TEST_DSN=postgresql://... pytest -m integration

Writes the ext_person_dna schema and, when pgvector is there, an
embedding_crew_test column; it never touches cre's own data.
"""

import asyncio
import os
from types import SimpleNamespace

import pytest

DSN = os.getenv("PERSON_DNA_TEST_DSN")
pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not DSN, reason="PERSON_DNA_TEST_DSN not set")]


def run(coro):
    return asyncio.run(coro)


def test_end_to_end():
    import asyncpg

    from cine_rec_person_dna import LAYER, build, load_postgres
    from cine_rec_person_dna.store import migrate, read_title_dna, write_build, write_embedding

    async def go():
        cat = await load_postgres(DSN)
        assert len(cat) > 100 and cat.credits
        dna = build(cat)
        pool = await asyncpg.create_pool(DSN, min_size=1, max_size=2)
        async with pool.acquire() as conn:
            await migrate(conn)
            assert await migrate(conn) == []           # idempotent
            counts = await write_build(conn, dna)
            assert counts["profiles"] == len(dna.profiles)
            has_vec = await conn.fetchval("SELECT 1 FROM pg_extension WHERE extname='vector'")
            if has_vec:
                try:
                    res = await write_embedding(conn, dna, "embedding_crew_test")
                    assert res["movie"] > 0
                finally:  # a failed assert must not leave a column in cre's tables
                    for table in ("tmdb_movies", "tmdb_tv"):
                        await conn.execute(
                            f"ALTER TABLE {table} DROP COLUMN IF EXISTS embedding_crew_test")

        from cine_rec_person_dna.layer import PersonDnaLayer

        token = await PersonDnaLayer().cache_token(pool)
        assert token == dna.build_id

        keys = [k for k in dna.titles.keys if any(dna.titles.director[dna.titles.index[k]])][:5]
        rows = await read_title_dna(pool, keys)
        assert set(rows) == set(keys)

        ctx = SimpleNamespace(pool=pool, config={})
        enriched = await LAYER.enrichers()[0].enrich(ctx, keys)
        assert all(enriched[k]["director_vec"] for k in keys)

        recalled = await LAYER.channels()[0].recall(ctx, keys)
        assert len(recalled) == len(keys)
        assert any(recalled), "kindred_directors found nothing for any seed"
        for seed, items in zip(keys, recalled):
            assert seed not in {r.key for r in items}
            assert len(items) <= 40
        await pool.close()

    run(go())
