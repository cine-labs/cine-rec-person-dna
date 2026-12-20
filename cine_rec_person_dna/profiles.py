"""Person profiles: quality, taste and character for every (person, role).

One row per (person_id, role) with at least ``min_credits`` credits in
that role. Five blocks, each a matrix over the same rows:

- **quality**  — readable numbers: shrunk rating, lift over the genre,
  consistency, career trajectory, reach, niche, hit rate.
- **genre**    — person × genre, credit-weighted, TF-IDF, L2.
- **topic**    — person × keyword topic (NMF over titles), L2.
- **style**    — person × character axis, z-scored within the role.
- **collab**   — truncated SVD of the person × title graph: people who
  keep working with the same circle land close together.
- **overview** — centroid of the overview embeddings of their titles.

Every average is weighted by `Credit.weight` (a lead counts more than a
supporting part) and every rating-type number is shrunk toward the role
average, so three films never outrank thirty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from .catalog import Catalog
from .titles import TitleFrame, build_title_frame

QUALITY_FIELDS = (
    "score",        # shrunk mean rating of their titles (TMDB scale)
    "lift",         # rating beyond what the genre/decade/medium predict
    "consistency",  # 1 = every title lands near their mean, 0 = all over
    "spread",       # weighted std of their titles' ratings (TMDB points)
    "trajectory",   # rating change per decade of career, shrunk
    "reach",        # z of mean log(vote_count) within the role
    "niche",        # z(score) - z(reach): + rated above its fame, - crowd-pleaser
    "hit_rate",     # share of titles in the catalog's top 20%
)

STYLE_AXES = (
    "dark",         # share of Horror/Thriller/Mystery/Crime
    "light",        # share of Comedy/Family/Romance/...
    "youth",        # share of Kids/Family/Animation
    "franchise",    # share of titles in a collection
    "tv",           # share of tv credits
    "non_english",  # share with a non-English original language
    "runtime",      # how long their films run vs the same genres
    "budget",       # log budget vs the same decade
    "era",          # median release year
    "focus",        # 1 = always the same themes, 0 = jumps around
    "loyalty",      # share of titles shared with a repeat collaborator
)

BLOCKS = ("genre", "topic", "tone", "style", "overview", "collab")
DEFAULT_BLOCK_WEIGHTS = {"genre": 0.2, "topic": 0.25, "tone": 0.1, "style": 0.2,
                         "overview": 0.15, "collab": 0.1}


@dataclass
class Config:
    min_credits: int = 3
    confident_credits: int = 5
    shrink: float = 3.0          # pseudo-credits pulling toward the role mean
    prior_votes: float = 150.0   # pseudo-votes in the per-title Bayesian rating
    n_topics: int = 32
    collab_dim: int = 64
    topic_min_df: int = 3
    topic_max_df: float = 0.15
    seed: int = 0
    block_weights: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_BLOCK_WEIGHTS))

    @classmethod
    def from_mapping(cls, m: Optional[dict]) -> "Config":
        c = cls()
        for k, v in (m or {}).items():
            if hasattr(c, k):
                setattr(c, k, v)
        return c


@dataclass
class Profiles:
    people: List[Tuple[int, str]]          # (person_id, role) per row
    index: Dict[Tuple[int, str], int]
    names: Dict[int, str]
    n_credits: np.ndarray
    first_year: np.ndarray
    last_year: np.ndarray
    quality: Dict[str, np.ndarray]
    versatility: np.ndarray                # normalised genre entropy, 0..1
    genre: np.ndarray                      # TF-IDF, L2 — for similarity
    genre_share: np.ndarray                # plain credit-weighted shares — for reading
    genre_names: List[str]
    topic: np.ndarray
    topic_terms: List[List[tuple]]
    tone: np.ndarray                       # person × tone, TF-IDF, L2
    tone_share: np.ndarray                 # shrunk share of their titles with each tone
    tone_names: List[str]
    tone_catalog_share: np.ndarray
    style: np.ndarray                      # z-scored within role
    style_raw: np.ndarray                  # same axes before z-scoring
    overview: Optional[np.ndarray]
    collab: np.ndarray
    partners: Dict[int, List[Tuple[int, int]]]   # row -> [(person_id, shared titles)]
    top_titles: Dict[int, List[tuple]]           # row -> [(key, title, year, quality)]
    genre_catalog_share: np.ndarray              # catalog genre mix, for "vs_catalog"
    config: Config
    frame: Optional[TitleFrame] = None           # only on a fresh build, not on load

    def __len__(self) -> int:
        return len(self.people)

    def rows_for(self, name_or_id, cat_names: Optional[Dict[int, str]] = None,
                 role: Optional[str] = None) -> List[int]:
        names = cat_names or self.names
        if isinstance(name_or_id, int):
            ids = {name_or_id}
        else:
            low = str(name_or_id).strip().lower()
            ids = {pid for pid, n in names.items() if n.lower() == low}
            if not ids:
                ids = {pid for pid, n in names.items() if low in n.lower()}
        rows = [i for i, (pid, r) in enumerate(self.people)
                if pid in ids and (role is None or r == role)]
        return sorted(rows, key=lambda i: -self.n_credits[i])

    # -- similarity -------------------------------------------------------
    def block(self, name: str) -> Optional[np.ndarray]:
        if name == "style":
            s = self.style
            n = np.linalg.norm(s, axis=1, keepdims=True)
            return np.divide(s, n, out=np.zeros_like(s), where=n > 0)
        return getattr(self, name)

    def similarity(self, a: int, b: Sequence[int] | np.ndarray,
                   weights: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, dict]:
        """Weighted mean of per-block cosines, row a vs rows b.

        A block either side is missing (no keywords, no embeddings) drops
        out of that pair's mean instead of counting as 0.
        """
        w = weights or self.config.block_weights
        b = np.asarray(b, dtype=int)
        num = np.zeros(len(b))
        den = np.zeros(len(b))
        parts = {}
        for name in BLOCKS:
            M = self.block(name)
            if M is None or M.shape[1] == 0 or w.get(name, 0) <= 0:
                continue
            va = M[a]
            if not np.any(va):
                continue
            Vb = M[b]
            cos = Vb @ va
            ok = np.any(Vb != 0, axis=1)
            parts[name] = np.where(ok, cos, np.nan)
            num += np.where(ok, w[name] * cos, 0.0)
            den += np.where(ok, w[name], 0.0)
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0), parts

    def nearest(self, row: int, k: int = 10, same_role: bool = True,
                weights: Optional[Dict[str, float]] = None) -> List[dict]:
        role = self.people[row][1]
        cand = np.array([i for i, (_, r) in enumerate(self.people)
                         if i != row and (not same_role or r == role)], dtype=int)
        if not len(cand):
            return []
        sim, parts = self.similarity(row, cand, weights)
        order = np.argsort(-sim)[:k]
        out = []
        for j in order:
            i = int(cand[j])
            pid, r = self.people[i]
            out.append({
                "person_id": pid, "name": self.names.get(pid, str(pid)), "role": r,
                "similarity": round(float(sim[j]), 4),
                "blocks": {n: round(float(v[j]), 3) for n, v in parts.items()
                           if not np.isnan(v[j])},
            })
        return out


# ---------------------------------------------------------------------------

def _wmean(values: np.ndarray, w: np.ndarray) -> float:
    ok = ~np.isnan(values)
    if not ok.any() or w[ok].sum() <= 0:
        return float("nan")
    return float(np.average(values[ok], weights=w[ok]))


def _zscore_within(values: np.ndarray, roles: List[str]) -> np.ndarray:
    out = np.zeros_like(values, dtype=float)
    for role in set(roles):
        rows = np.array([i for i, r in enumerate(roles) if r == role])
        for j in range(values.shape[1]):
            v = values[rows, j]
            ok = ~np.isnan(v)
            if ok.sum() < 2:
                continue
            mu, sd = v[ok].mean(), v[ok].std()
            z = np.where(ok, (v - mu) / (sd if sd > 1e-9 else 1.0), 0.0)
            out[rows, j] = np.clip(z, -4, 4)
    return out


def _slope(year: np.ndarray, q: np.ndarray, w: np.ndarray) -> float:
    ok = ~np.isnan(year)
    if ok.sum() < 4:
        return 0.0
    y, v, ww = year[ok], q[ok], w[ok]
    if y.max() - y.min() < 6:
        return 0.0
    ym = np.average(y, weights=ww)
    var = np.average((y - ym) ** 2, weights=ww)
    if var <= 0:
        return 0.0
    cov = np.average((y - ym) * (v - np.average(v, weights=ww)), weights=ww)
    n = ok.sum()
    return float(cov / var * 10.0 * n / (n + 3.0))  # per decade, shrunk


def build_profiles(cat: Catalog, config: Optional[Config] = None,
                   frame: Optional[TitleFrame] = None) -> Profiles:
    cfg = config or Config()
    fr = frame or build_title_frame(cat, cfg.prior_votes, cfg.n_topics,
                                    cfg.topic_min_df, cfg.topic_max_df, cfg.seed)
    T = len(fr.keys)

    groups = cat.by_person_role()
    people = sorted(k for k, cs in groups.items() if len(cs) >= cfg.min_credits)
    index = {k: i for i, k in enumerate(people)}
    P = len(people)
    roles = [r for _, r in people]

    # person × title incidence (credit weights) for the profiled rows
    r_, c_, v_ = [], [], []
    for i, k in enumerate(people):
        for cr in groups[k]:
            r_.append(i)
            c_.append(fr.index[cr.key])
            v_.append(cr.weight)
    W = sparse.csr_matrix((v_, (r_, c_)), shape=(P, T))
    wsum = np.asarray(W.sum(axis=1)).ravel()
    n_credits = np.array([len(groups[k]) for k in people])

    # ---- quality ------------------------------------------------------
    q = fr.quality
    raw_mean = np.asarray(W @ q).ravel() / np.maximum(wsum, 1e-9)
    role_mu = {r: float(np.average(raw_mean[[i for i, x in enumerate(roles) if x == r]],
                                   weights=wsum[[i for i, x in enumerate(roles) if x == r]]))
               for r in set(roles)}
    k_ = cfg.shrink
    score = np.array([(wsum[i] * raw_mean[i] + k_ * role_mu[roles[i]]) / (wsum[i] + k_)
                      for i in range(P)])
    lift = np.asarray(W @ fr.lift).ravel() / (wsum + k_)
    spread = np.zeros(P)
    traj = np.zeros(P)
    hit = np.asarray(W @ (q >= fr.hit_threshold).astype(float)).ravel() / np.maximum(wsum, 1e-9)
    first = np.full(P, np.nan)
    last = np.full(P, np.nan)
    top_titles: Dict[int, List[tuple]] = {}
    for i in range(P):
        row = W.getrow(i)
        cols, w = row.indices, row.data
        dev = q[cols] - raw_mean[i]
        spread[i] = math.sqrt(float(np.average(dev ** 2, weights=w)))
        traj[i] = _slope(fr.year[cols], q[cols], w)
        yrs = fr.year[cols][~np.isnan(fr.year[cols])]
        if yrs.size:
            first[i], last[i] = yrs.min(), yrs.max()
        best = cols[np.argsort(-(q[cols] + 0.05 * fr.log_votes[cols]))][:5]
        top_titles[i] = [(fr.keys[j], cat.titles[fr.keys[j]].title,
                          None if np.isnan(fr.year[j]) else int(fr.year[j]),
                          round(float(q[j]), 2)) for j in best]
    consistency = np.exp(-spread / max(fr.rating_std, 1e-6))
    reach_raw = np.asarray(W @ fr.log_votes).ravel() / np.maximum(wsum, 1e-9)
    zq = _zscore_within(np.c_[score, reach_raw], roles)
    quality = {
        "score": score, "lift": lift, "consistency": consistency, "spread": spread,
        "trajectory": traj, "reach": zq[:, 1], "niche": zq[:, 0] - zq[:, 1],
        "hit_rate": hit,
    }

    # ---- taste: genres ------------------------------------------------
    Gn = sparse.csr_matrix(fr.G.multiply(1.0 / np.maximum(fr.G.sum(axis=1), 1)))
    gcount = np.asarray((W @ Gn).todense())            # weighted genre mass
    df = np.asarray((fr.G > 0).sum(axis=0)).ravel()
    idf = np.log((1.0 + T) / (1.0 + df)) + 1.0
    genre = gcount * idf
    gn = np.linalg.norm(genre, axis=1, keepdims=True)
    genre = np.divide(genre, gn, out=np.zeros_like(genre), where=gn > 0)
    share = gcount / np.maximum(gcount.sum(axis=1, keepdims=True), 1e-9)
    ent = -(np.where(share > 0, share * np.log(np.where(share > 0, share, 1)), 0)).sum(axis=1)
    versatility = ent / math.log(max(2, len(fr.genres)))

    # ---- taste: topics ------------------------------------------------
    if fr.topics.shape[1]:
        has = (np.abs(fr.topics).sum(axis=1) > 0).astype(float)
        num = np.asarray(W @ fr.topics)
        den = np.asarray(W @ has).ravel()
        mean_t = np.divide(num, den[:, None], out=np.zeros_like(num), where=den[:, None] > 0)
        # resultant length of unit topic vectors, corrected for sample
        # size: n random directions have length ~1/sqrt(n), which would
        # make everyone with a long career look "unfocused".
        r = np.linalg.norm(mean_t, axis=1)
        den2 = np.asarray(W.power(2) @ has).ravel()
        n_eff = np.divide(den ** 2, den2, out=np.zeros_like(den), where=den2 > 0)
        focus = np.sqrt(np.clip((n_eff * r ** 2 - 1.0) / np.maximum(n_eff - 1.0, 1e-9), 0, 1))
        focus = np.where(n_eff > 1.5, focus, np.nan)
        tn = np.linalg.norm(mean_t, axis=1, keepdims=True)
        topic = np.divide(mean_t, tn, out=np.zeros_like(mean_t), where=tn > 0)
    else:
        topic = np.zeros((P, 0))
        focus = np.full(P, np.nan)

    # ---- taste: tone ---------------------------------------------------
    if fr.tone.shape[1]:
        tone_mass = np.asarray((W @ fr.tone).todense())
        has_tone = np.asarray(W @ (np.asarray(fr.tone.sum(axis=1)).ravel() > 0)).ravel()
        # two pseudo-titles without the tag: one tagged title is a hint, not 100%
        tone_share = tone_mass / (has_tone[:, None] + 2.0)
        tdf = np.asarray(fr.tone.sum(axis=0)).ravel()
        tone = tone_mass * (np.log((1.0 + T) / (1.0 + tdf)) + 1.0)
        tnn = np.linalg.norm(tone, axis=1, keepdims=True)
        tone = np.divide(tone, tnn, out=np.zeros_like(tone), where=tnn > 0)
        n_toned = max(1.0, float((np.asarray(fr.tone.sum(axis=1)).ravel() > 0).sum()))
        tone_cat = tdf / n_toned
    else:
        tone = tone_share = np.zeros((P, 0))
        tone_cat = np.zeros(0)

    # ---- collaboration graph -----------------------------------------
    all_people = sorted({c.person_id for c in cat.credits})
    pidx = {p: j for j, p in enumerate(all_people)}
    ar, ac = [], []
    seen = set()
    for c in cat.credits:
        k2 = (pidx[c.person_id], fr.index[c.key])
        if k2 not in seen:
            seen.add(k2)
            ar.append(k2[0])
            ac.append(k2[1])
    A = sparse.csr_matrix((np.ones(len(ar)), (ar, ac)), shape=(len(all_people), T))
    Ap = A[[pidx[p] for p, _ in people]]
    shared = (Ap @ A.T).tocsr()                          # profiled × everyone
    partners: Dict[int, List[Tuple[int, int]]] = {}
    loyalty = np.zeros(P)
    for i, (pid, _) in enumerate(people):
        row = shared.getrow(i)
        mask = (row.data >= 2) & (row.indices != pidx[pid])
        rep = row.indices[mask]
        cnt = row.data[mask]
        order = np.argsort(-cnt)[:12]
        partners[i] = [(all_people[rep[j]], int(cnt[j])) for j in order]
        if rep.size:
            hit_titles = np.asarray(A[rep].sum(axis=0)).ravel() > 0
            mine = Ap.getrow(i).indices
            loyalty[i] = float(hit_titles[mine].mean()) if mine.size else 0.0

    from sklearn.decomposition import TruncatedSVD

    dim = int(min(cfg.collab_dim, max(1, min(A.shape) - 1)))
    if dim >= 2:
        # columns scaled like idf: a title with 200 credits says less about
        # who you work with than a two-hander
        col_n = np.asarray(A.sum(axis=0)).ravel()
        A_w = A @ sparse.diags(1.0 / np.sqrt(np.maximum(col_n, 1)))
        svd = TruncatedSVD(n_components=dim, random_state=cfg.seed)
        emb = svd.fit_transform(A_w)
        collab = emb[[pidx[p] for p, _ in people]]
        cn = np.linalg.norm(collab, axis=1, keepdims=True)
        collab = np.divide(collab, cn, out=np.zeros_like(collab), where=cn > 0)
    else:
        collab = np.zeros((P, 0))

    # ---- overview centroid -------------------------------------------
    overview = None
    if fr.overview is not None:
        ok = ~np.isnan(fr.overview[:, 0])
        ov_in = np.where(ok[:, None], fr.overview, 0.0)
        num = np.asarray(W @ ov_in)
        den = np.asarray(W @ ok.astype(float)).ravel()
        ov = np.divide(num, den[:, None], out=np.zeros_like(num), where=den[:, None] > 0)
        on = np.linalg.norm(ov, axis=1, keepdims=True)
        overview = np.divide(ov, on, out=np.zeros_like(ov), where=on > 0).astype(np.float32)

    # ---- character axes ----------------------------------------------
    def wm(v: np.ndarray) -> np.ndarray:
        return np.array([_wmean(v[W.getrow(i).indices], W.getrow(i).data) for i in range(P)])

    era = np.array([np.nan if np.isnan(first[i]) else
                    _wmean(fr.year[W.getrow(i).indices], W.getrow(i).data) for i in range(P)])
    style_raw = np.c_[
        wm(fr.dark), wm(fr.light), wm(fr.youth), wm(fr.franchise), wm(fr.tv),
        wm(fr.non_english), wm(fr.runtime_z), wm(fr.budget_z), era, focus, loyalty,
    ]
    style = _zscore_within(style_raw, roles)

    return Profiles(
        people=people, index=index, names=dict(cat.names), n_credits=n_credits,
        first_year=first, last_year=last, quality=quality, versatility=versatility,
        genre=genre, genre_share=share, genre_names=list(fr.genres), topic=topic,
        topic_terms=fr.topic_terms, tone=tone, tone_share=tone_share,
        tone_names=list(fr.tones), tone_catalog_share=tone_cat,
        style=style, style_raw=style_raw,
        overview=overview, collab=collab, partners=partners, top_titles=top_titles,
        genre_catalog_share=_catalog_share(fr), config=cfg, frame=fr,
    )


def _catalog_share(fr: TitleFrame) -> np.ndarray:
    s = np.asarray(fr.G.sum(axis=0)).ravel().astype(float)
    return s / max(s.sum(), 1e-9)


# ---------------------------------------------------------------------------
# readable view
# ---------------------------------------------------------------------------

def topic_label(terms: List[tuple], n: int = 3) -> str:
    return ", ".join(t for t, _ in terms[:n])


def describe(p: Profiles, row: int, n_genres: int = 4, n_topics: int = 3) -> dict:
    """A JSON-friendly profile for one row — what `person-dna show` prints."""
    pid, role = p.people[row]
    # genre "signature": where their share beats the catalog's share
    gshare = p.genre[row]
    mass = p.genre_share[row]
    cat_share = p.genre_catalog_share
    sig = sorted(range(len(p.genre_names)), key=lambda j: -gshare[j])[:n_genres]
    themes = []
    if p.topic.shape[1]:
        for j in np.argsort(-p.topic[row])[:n_topics]:
            if p.topic[row, j] > 0.15:
                themes.append({"topic": topic_label(p.topic_terms[j]),
                               "weight": round(float(p.topic[row, j]), 3)})
    tones = []
    if p.tone_share.shape[1]:
        lift = p.tone_share[row] / np.maximum(p.tone_catalog_share, 1e-6)
        for j in np.argsort(-(p.tone_share[row] * np.log1p(lift)))[:n_topics]:
            if p.tone_share[row, j] >= 0.2 and lift[j] > 1.2:
                tones.append({"tone": p.tone_names[j],
                              "share": round(float(p.tone_share[row, j]), 2),
                              "vs_catalog": round(float(lift[j]), 2)})
    axes = {a: round(float(p.style[row, j]), 2) for j, a in enumerate(STYLE_AXES)}
    traits = sorted(axes.items(), key=lambda kv: -abs(kv[1]))[:4]
    q = {k: round(float(v[row]), 3) for k, v in p.quality.items()}
    return {
        "person_id": pid,
        "name": p.names.get(pid, str(pid)),
        "role": role,
        "credits": int(p.n_credits[row]),
        "confident": bool(p.n_credits[row] >= p.config.confident_credits),
        "years": [None if np.isnan(p.first_year[row]) else int(p.first_year[row]),
                  None if np.isnan(p.last_year[row]) else int(p.last_year[row])],
        "quality": q,
        "taste": {
            "genres": [{"genre": p.genre_names[j],
                        "share": round(float(mass[j]), 3),
                        "vs_catalog": round(float(mass[j] / max(cat_share[j], 1e-6)), 2)}
                       for j in sig if gshare[j] > 0],
            "versatility": round(float(p.versatility[row]), 3),
            "themes": themes,
            "tones": tones,
        },
        "character": {"axes": axes,
                      "stands_out": [f"{'+' if v > 0 else '-'}{k}" for k, v in traits
                                     if abs(v) >= 1.0]},
        "circle": [{"person_id": o, "name": p.names.get(o, str(o)), "shared": s}
                   for o, s in p.partners.get(row, [])[:6]],
        "best": [{"title": t, "year": y, "rating": r} for _, t, y, r in p.top_titles[row]],
    }
