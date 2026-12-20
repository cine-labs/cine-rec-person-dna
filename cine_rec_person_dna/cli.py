"""person-dna command line.

    person-dna fetch  --dsn $DSN --out data/credits.jsonl.gz      # needs TMDB_API_KEY
    person-dna build  --jsonl data/credits.jsonl.gz --out build/
    person-dna build  --dsn $DSN --out build/ --write-db --embedding-column embedding_crew
    person-dna show    "Hayao Miyazaki" --build build/ --role director
    person-dna similar "Hayao Miyazaki" --build build/ --role director
    person-dna rank    director --by lift --build build/
    person-dna titles  "Spirited Away" --build build/ --jsonl data/credits.jsonl.gz
    person-dna migrate --dsn $DSN
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _config(args):
    from .profiles import Config

    c = Config()
    c.min_credits = args.min_credits
    c.n_topics = args.topics
    return c


async def _catalog(args):
    from .catalog import merge
    from .sources import load_jsonl, load_postgres

    parts = []
    if args.dsn:
        parts.append(await load_postgres(args.dsn, args.overview_column))
    if args.jsonl:
        parts.append(load_jsonl(args.jsonl))
    if not parts:
        raise SystemExit("give --jsonl and/or --dsn")
    return parts[0] if len(parts) == 1 else merge(parts)


async def cmd_build(args) -> None:
    from .build import build

    t0 = time.time()
    cat = await _catalog(args)
    print(f"catalog: {len(cat)} titles, {len(cat.credits)} credits, "
          f"{len(cat.names)} people ({time.time() - t0:.1f}s)", file=sys.stderr)
    dna = build(cat, _config(args))
    print(f"profiles: {len(dna.profiles)} (person, role) rows ({time.time() - t0:.1f}s)",
          file=sys.stderr)
    if args.out:
        dna.save(args.out)
        print(f"saved to {args.out}", file=sys.stderr)
    if args.write_db or args.embedding_column:
        import asyncpg

        from .store import migrate, write_build, write_embedding

        dsn = args.write_dsn or args.dsn
        if not dsn:
            raise SystemExit("--write-db needs --dsn or --write-dsn")
        conn = await asyncpg.connect(dsn)
        try:
            await migrate(conn)
            if args.write_db:
                _print(await write_build(conn, dna))
            if args.embedding_column:
                _print(await write_embedding(conn, dna, args.embedding_column))
        finally:
            await conn.close()


async def cmd_fetch(args) -> None:
    from .fetch import fetch_titles, keys_from_db, read_keys

    if args.ids:
        keys = read_keys(Path(args.ids))
    elif args.dsn:
        keys = await keys_from_db(args.dsn, args.min_votes)
    else:
        raise SystemExit("give --dsn or --ids")
    _print(await fetch_titles(keys, Path(args.out), rate=args.rate))


async def cmd_migrate(args) -> None:
    import asyncpg

    from .store import migrate

    conn = await asyncpg.connect(args.dsn)
    try:
        _print({"applied": await migrate(conn)})
    finally:
        await conn.close()


def _load(args):
    from .build import PersonDNA

    return PersonDNA.load(args.build)


def cmd_show(args) -> None:
    who = int(args.who) if args.who.isdigit() else args.who
    found = _load(args).show(who, role=args.role)
    if not found:
        raise SystemExit(f"no profile for {args.who!r} (fewer credits than min_credits?)")
    _print(found if args.all else found[0])


def cmd_similar(args) -> None:
    who = int(args.who) if args.who.isdigit() else args.who
    _print(_load(args).similar(who, role=args.role, k=args.k, same_role=not args.any_role))


def cmd_rank(args) -> None:
    _print(_load(args).rank(args.role, by=args.by, min_credits=args.min, k=args.k))


def cmd_titles(args) -> None:
    from .sources import load_jsonl
    from .title_dna import nearest_titles

    dna = _load(args)
    cat = load_jsonl(args.jsonl)
    low = args.title.lower()
    keys = [k for k, t in cat.titles.items() if t.title.lower() == low]
    if not keys:
        raise SystemExit(f"no title {args.title!r}")
    _print([{"title": cat.titles[k].title, "media_type": k[1], "similarity": round(s, 3)}
            for k, s in nearest_titles(dna.titles, keys[0], args.k)])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="person-dna")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build profiles from TMDB json and/or the cre DB")
    b.add_argument("--jsonl", nargs="*", help="TMDB payload files (.jsonl / .jsonl.gz)")
    b.add_argument("--dsn", default=os.getenv("DATABASE_URL"), help="read the cre catalog")
    b.add_argument("--overview-column", default=None,
                   help="embedding column for the overview centroid (default embedding_minilm)")
    b.add_argument("--out", help="save the build to this folder")
    b.add_argument("--write-db", action="store_true", help="write ext_person_dna.* tables")
    b.add_argument("--write-dsn", default=None, help="write to another DB than --dsn")
    b.add_argument("--embedding-column", default=None,
                   help="also write the title DNA as a pgvector column (e.g. embedding_crew)")
    b.add_argument("--min-credits", type=int, default=3)
    b.add_argument("--topics", type=int, default=32)

    f = sub.add_parser("fetch", help="pull full credits + keywords from TMDB")
    f.add_argument("--dsn", default=os.getenv("DATABASE_URL"), help="take the ids from cre")
    f.add_argument("--ids", help="or a file with movie:155 / tv:1396 lines")
    f.add_argument("--out", required=True)
    f.add_argument("--min-votes", type=int, default=0)
    f.add_argument("--rate", type=float, default=35.0)

    m = sub.add_parser("migrate", help="create/upgrade the ext_person_dna schema")
    m.add_argument("--dsn", default=os.getenv("DATABASE_URL"), required=False)

    for name, fn, hlp in (("show", cmd_show, "one person's profile"),
                          ("similar", cmd_similar, "people with the closest profiles")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("who", help="name or TMDB person id")
        s.add_argument("--build", required=True)
        s.add_argument("--role", default=None)
        s.add_argument("-k", type=int, default=10)
        s.add_argument("--all", action="store_true", help="show: every role")
        s.add_argument("--any-role", action="store_true", help="similar: across roles")
        s.set_defaults(fn=fn)

    r = sub.add_parser("rank", help="leaderboard on one quality field or style axis")
    r.add_argument("role")
    r.add_argument("--by", default="lift")
    r.add_argument("--min", type=int, default=5)
    r.add_argument("-k", type=int, default=20)
    r.add_argument("--build", required=True)
    r.set_defaults(fn=cmd_rank)

    t = sub.add_parser("titles", help="nearest titles by who made them")
    t.add_argument("title")
    t.add_argument("--build", required=True)
    t.add_argument("--jsonl", nargs="+", required=True)
    t.add_argument("-k", type=int, default=10)
    t.set_defaults(fn=cmd_titles)

    args = ap.parse_args(argv)
    if args.cmd == "build":
        asyncio.run(cmd_build(args))
    elif args.cmd == "fetch":
        asyncio.run(cmd_fetch(args))
    elif args.cmd == "migrate":
        if not args.dsn:
            raise SystemExit("--dsn or DATABASE_URL required")
        asyncio.run(cmd_migrate(args))
    else:
        args.fn(args)


if __name__ == "__main__":
    main()
