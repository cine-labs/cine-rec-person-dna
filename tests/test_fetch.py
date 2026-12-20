import gzip
import json

from cine_rec_person_dna.fetch import done_keys, read_keys


def test_read_keys(tmp_path):
    f = tmp_path / "ids.txt"
    f.write_text("# comment\nmovie:155\ntv:1396\n27205,movie\n603\n")
    assert read_keys(f) == [(155, "movie"), (1396, "tv"), (27205, "movie"), (603, "movie")]


def test_resume_skips_done_and_survives_a_truncated_tail(tmp_path):
    out = tmp_path / "c.jsonl.gz"
    with gzip.open(out, "wt") as fh:
        fh.write(json.dumps({"media_type": "movie", "payload": {"id": 1}}) + "\n")
        fh.write(json.dumps({"media_type": "tv", "payload": {"id": 1}}) + "\n")
    raw = out.read_bytes()
    out.write_bytes(raw[:-6])          # a run killed mid-write
    got = done_keys(out)
    assert got <= {(1, "movie"), (1, "tv")}
    assert (1, "movie") in got


def test_fetch_against_a_fake_tmdb(tmp_path):
    import asyncio

    import pytest

    web = pytest.importorskip("aiohttp.web")
    from cine_rec_person_dna.fetch import fetch_titles
    from cine_rec_person_dna.sources import load_jsonl

    calls = []

    async def detail(request):
        media, tid = request.match_info["media"], int(request.match_info["tid"])
        calls.append((media, tid, request.query.get("append_to_response")))
        if tid == 404:
            return web.Response(status=404)
        if tid == 429 and len([c for c in calls if c[1] == 429]) == 1:
            return web.Response(status=429, headers={"Retry-After": "0"})
        return web.json_response({
            "id": tid, "title": f"t{tid}", "name": f"t{tid}", "genres": [{"name": "Drama"}],
            "credits": {"cast": [{"id": 1, "name": "a", "order": 0}],
                        "crew": [{"id": 2, "name": "d", "job": "Director"}]},
            "keywords": {"keywords": [{"name": "heist"}]}})

    async def go():
        app = web.Application()
        app.router.add_get("/{media}/{tid}", detail)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        out = tmp_path / "c.jsonl.gz"
        keys = [(1, "movie"), (2, "tv"), (404, "movie"), (429, "movie")]
        try:
            s1 = await fetch_titles(keys, out, rate=500, api_key="k", api_base=base)
            s2 = await fetch_titles(keys, out, rate=500, api_key="k", api_base=base)
        finally:
            await runner.cleanup()
        return s1, s2, out

    s1, s2, out = asyncio.run(go())
    assert s1["ok"] == 3 and s1["missing"] == 1
    assert s2["todo"] == 1                      # only the 404 is retried on resume
    assert ("tv", 2, "credits,keywords,aggregate_credits") in calls
    cat = load_jsonl(out)
    assert set(cat.titles) == {(1, "movie"), (2, "tv"), (429, "movie")}


def _write(path, ids, mode="wt"):
    with gzip.open(path, mode) as fh:
        for i in ids:
            fh.write(json.dumps({"media_type": "movie",
                                 "payload": {"id": i, "title": f"t{i}", "pad": "x" * 200}}) + "\n")


def test_resume_after_a_hard_kill_keeps_the_file_readable(tmp_path):
    from cine_rec_person_dna.fetch import repair
    from cine_rec_person_dna.sources import load_jsonl

    out = tmp_path / "c.jsonl.gz"
    _write(out, range(1, 300))
    raw = out.read_bytes()
    out.write_bytes(raw[:-300])        # kill -9: no gzip trailer, half a line
    survived = done_keys(out)
    assert 0 < len(survived) < 299

    assert repair(out) is True         # what fetch_titles does before appending
    assert repair(out) is False        # and only once
    assert done_keys(out) == survived
    _write(out, [9999], mode="at")     # the resumed run appends a new member

    cat = load_jsonl(out)
    assert set(cat.titles) == survived | {(9999, "movie")}


def test_repair_refuses_a_file_fetch_did_not_write(tmp_path):
    import pytest

    from cine_rec_person_dna.fetch import repair

    plain = tmp_path / "mine.jsonl"
    plain.write_text('{"id": 1}\n')
    with pytest.raises(SystemExit):
        repair(plain)
    assert plain.read_text() == '{"id": 1}\n'


def test_load_jsonl_detects_gzip_by_content_not_name(tmp_path):
    from cine_rec_person_dna.sources import load_jsonl

    out = tmp_path / "credits.jsonl"   # fetch --out without .gz still writes gzip
    _write(out, [1, 2])
    assert set(load_jsonl(out).titles) == {(1, "movie"), (2, "movie")}
