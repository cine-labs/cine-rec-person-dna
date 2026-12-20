"""Pull full credits + keywords from TMDB for the titles you already have.

cre's ingest keeps 5 cast and 5 crew jobs, which is enough for ranking
but thin for "who is this person". Rather than re-ingesting, this pulls
one detail call per title (credits and keywords ride along via
``append_to_response``) into a gzipped JSONL that ``load_jsonl`` reads.

- Resumable: titles already in the output file are skipped, so a run
  that dies halfway just continues. A tail damaged by a hard kill is
  cut off first (``repair``), so the file stays readable end to end.
- One call per title. 20k titles at 35 req/s is ~10 minutes.
- Auth: ``TMDB_API_KEY`` (v3 key) or ``TMDB_READ_TOKEN`` (v4 bearer).
"""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import time
import zlib
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Set

from .catalog import MediaKey
from .sources import is_gzip

API_BASE = "https://api.themoviedb.org/3"
_DAMAGE = (EOFError, OSError, zlib.error, json.JSONDecodeError, UnicodeDecodeError)


class _Bucket:
    def __init__(self, rate: float) -> None:
        self.rate = rate
        self.tokens = 1.0
        self.t = time.monotonic()
        self.lock = asyncio.Lock()

    async def take(self) -> None:
        async with self.lock:
            while True:
                now = time.monotonic()
                self.tokens = min(1.0, self.tokens + (now - self.t) * self.rate)
                self.t = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                await asyncio.sleep((1.0 - self.tokens) / self.rate)


def _good_lines(path: Path) -> Iterator[tuple]:
    """Complete lines of ``path``, stopping at the first damaged one.

    A run killed mid-write leaves a gzip member without its trailer and
    usually half a JSON line. Everything before that is still good.
    """
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.endswith("\n"):
                raise EOFError("incomplete last line")
            if line.strip():
                yield line, json.loads(line)


def _is_clean(path: Path) -> bool:
    try:
        for _ in _good_lines(path):
            pass
    except _DAMAGE:
        return False
    return True


def repair(path: Path) -> bool:
    """Rewrite ``path`` without its damaged tail. -> True if it had one.

    Appending after a truncated gzip member would make every record
    written after it unreadable, so a resumed run repairs first. The
    copy is streamed (a full catalog is gigabytes once decompressed) and
    swapped in atomically.
    """
    if not path.exists() or path.stat().st_size == 0:
        return False
    if not is_gzip(path):
        raise SystemExit(f"{path} exists and is not a gzip file written by fetch")
    if _is_clean(path):
        return False
    tmp = path.with_name(path.name + ".repair")
    with gzip.open(tmp, "wt", encoding="utf-8") as out:
        try:
            for line, _ in _good_lines(path):
                out.write(line)
        except _DAMAGE:
            pass
    os.replace(tmp, path)
    return True


def done_keys(path: Path) -> Set[MediaKey]:
    if not path.exists():
        return set()
    out: Set[MediaKey] = set()
    try:
        for _, rec in _good_lines(path):
            p = rec.get("payload") or {}
            if p.get("id"):
                out.add((int(p["id"]), rec.get("media_type") or "movie"))
    except _DAMAGE:
        pass  # truncated tail from a killed run; the rest is still good
    return out


def read_keys(path: Path) -> List[MediaKey]:
    """One title per line: ``movie:155``, ``tv:1396`` or ``155,movie``."""
    keys: List[MediaKey] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            m, i = line.split(":", 1)
        else:
            i, m = (line.split(",") + ["movie"])[:2]
        keys.append((int(i), m.strip() or "movie"))
    return keys


async def keys_from_db(dsn: str, min_votes: int = 0) -> List[MediaKey]:
    import asyncpg

    from .sources import _sql

    conn = await asyncpg.connect(dsn)
    try:
        rows = await conn.fetch(_sql(
            "SELECT id, media_type FROM {t_tmdb_media} "
            "WHERE NOT adult AND COALESCE(vote_count, 0) >= $1 "
            "ORDER BY vote_count DESC NULLS LAST"), min_votes)
    finally:
        await conn.close()
    return [(int(r["id"]), r["media_type"]) for r in rows]


async def fetch_titles(keys: Iterable[MediaKey], out: Path, rate: float = 35.0,
                       concurrency: int = 16, api_key: Optional[str] = None,
                       token: Optional[str] = None, log_every: int = 500,
                       api_base: str = API_BASE) -> dict:
    import aiohttp

    api_key = api_key or os.getenv("TMDB_API_KEY")
    token = token or os.getenv("TMDB_READ_TOKEN")
    if not api_key and not token:
        raise SystemExit("set TMDB_API_KEY or TMDB_READ_TOKEN")
    out = Path(out)
    repaired = repair(out)
    have = done_keys(out)
    todo = [k for k in dict.fromkeys(keys) if k not in have]
    stats = {"skipped": len(have), "todo": len(todo), "ok": 0, "missing": 0, "failed": 0,
             "repaired": repaired}
    if not todo:
        return stats

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    bucket = _Bucket(rate)
    queue: asyncio.Queue = asyncio.Queue()
    for k in todo:
        queue.put_nowait(k)
    write_lock = asyncio.Lock()
    fh = gzip.open(out, "at", encoding="utf-8")

    async def get(session, key: MediaKey) -> Optional[dict]:
        tid, media = key
        extra = "credits,keywords,aggregate_credits" if media == "tv" else "credits,keywords"
        params = {"language": "en-US", "append_to_response": extra}
        if api_key and not token:
            params["api_key"] = api_key
        url = f"{api_base}/{media}/{tid}"
        for attempt in range(4):
            await bucket.take()
            try:
                async with session.get(url, params=params,
                                       timeout=aiohttp.ClientTimeout(total=20)) as r:
                    if r.status == 404:
                        return {}
                    if r.status in (429, 500, 502, 503, 504):
                        await asyncio.sleep(float(r.headers.get("Retry-After", 2 ** attempt)))
                        continue
                    if r.status in (401, 403):
                        raise SystemExit(f"TMDB rejected the credentials (HTTP {r.status})")
                    r.raise_for_status()
                    return await r.json()
            except (aiohttp.ClientError, asyncio.TimeoutError):
                await asyncio.sleep(2 ** attempt)
        return None

    async def worker(session) -> None:
        while True:
            try:
                key = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            payload = await get(session, key)
            if payload is None:
                stats["failed"] += 1
                continue
            if not payload:
                stats["missing"] += 1
                continue
            async with write_lock:
                fh.write(json.dumps({"media_type": key[1], "payload": payload},
                                    ensure_ascii=False) + "\n")
                stats["ok"] += 1
                if log_every and stats["ok"] % log_every == 0:
                    print(f"  fetched {stats['ok']}/{len(todo)}", flush=True)

    try:
        async with aiohttp.ClientSession(headers=headers) as session:
            await asyncio.gather(*(worker(session) for _ in range(concurrency)))
    finally:
        fh.close()
    return stats
