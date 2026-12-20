# Security Policy

## Supported versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | yes       |

## Reporting a vulnerability

Report it privately through GitHub: **Security → Report a vulnerability** on
[cine-labs/cine-rec-person-dna](https://github.com/cine-labs/cine-rec-person-dna/security/advisories/new).
Please do not open a public issue for anything involving credentials,
injection payloads, or private data. Include the package version, the cre
version, and a minimal reproduction.

## Scope notes

- Secrets are read from the environment only and never logged or written:
  `TMDB_API_KEY` / `TMDB_READ_TOKEN` (used by `person-dna fetch`) and
  `DATABASE_URL` (the default `--dsn` of `build`, `fetch` and `migrate`).
  `fetch` prints progress counts only; a rejected key surfaces as an HTTP
  status, never the key itself.
- The only outbound calls are to `api.themoviedb.org` (`fetch`) and to the
  Postgres named by the DSN. All SQL that varies at runtime goes through
  asyncpg `$n` parameters; the identifiers spliced into SQL are cre's table
  names (from its `tables` registry) and the optional embedding column name
  (accepted only if alphanumeric/underscore) — operator configuration, never
  request data. Report anything that breaks that promise.
- The package writes to its own schema `ext_person_dna` and, only when asked,
  to the `embedding_crew` column of `tmdb_movies` / `tmdb_tv`. Report
  anything that writes elsewhere.
