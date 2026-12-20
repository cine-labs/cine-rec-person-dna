"""Per-title signals that person profiles are averaged from.

Everything here is a property of ONE title: its shrunk rating, how much
better or worse it rated than its genre/era would predict, its topic
mix, and the yes/no facts the style axes count (dark, youth, franchise,
tv, non-English...). Person profiles are weighted means of these rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import sparse

from .catalog import Catalog, MediaKey

# Same sets cre's scoring uses, so "dark" here means what it means there.
try:  # pragma: no cover - exercised only when cre is installed
    from cine_rec_engine.scoring import (  # type: ignore
        DARK_GENRES,
        LIGHT_GENRES,
        META_KEYWORD_STOPWORDS,
        YOUTH_GENRES,
    )
except Exception:  # standalone
    LIGHT_GENRES = {"Comedy", "Family", "Music", "Romance", "Soap", "Kids", "Animation"}
    DARK_GENRES = {"Horror", "Thriller", "Mystery", "Crime"}
    YOUTH_GENRES = {"Kids", "Family", "Animation", "Soap"}
    META_KEYWORD_STOPWORDS = frozenset({
        "based on novel or book", "based on book", "based on novel", "based on play",
        "based on true story", "based on comic", "based on manga",
        "based on video game", "based on tv series", "woman director", "sequel",
        "prequel", "remake", "spin off", "duringcreditsstinger",
        "aftercreditsstinger", "short film", "biography", "silent film", "3d",
        "imax", "anime", "adaptation", "reboot",
    })

# TMDB's mood tags ("amused", "suspenseful", "admiring"...) describe how
# a title feels, not what it is about. Mixed into the keyword topics they
# produce nonsense themes like "excited, exhilarated, spaghetti western",
# so they get their own small tone profile instead.
TONE_KEYWORDS = frozenset({
    "absurd", "admiring", "adoring", "aggressive", "amused", "angry", "anxious",
    "appreciative", "approving", "audacious", "awestruck", "bewildered", "bleak", "bold",
    "celebratory", "cheerful", "comforting", "compassionate", "complex", "complicated",
    "cozy", "critical", "dark", "defiant", "depressing", "disheartened", "distressing",
    "disturbing", "dramatic", "empathetic", "enthusiastic", "euphoric", "excited",
    "exhilarated", "feel-good", "frustrated", "gloomy", "gritty", "harsh", "heartwarming",
    "hilarious", "hopeful", "horrified", "informative", "inspirational", "intense",
    "introspective", "joyful", "lighthearted", "loving", "melancholy", "mean spirited",
    "nostalgic", "ominous", "philosophical", "playful", "powerful", "provocative",
    "reflective", "romantic", "sad", "sarcastic", "scared", "sentimental", "sincere",
    "suspenseful", "sympathetic", "tense", "uplifting", "vibrant", "whimsical", "wistful",
    "witty", "dignified", "enchant", "frightened", "grim", "kind",
})

# TMDB tv genre names that mean the same thing as movie ones. Merging
# them keeps a director who works in both media on one genre axis.
GENRE_ALIASES = {
    "Action & Adventure": ["Action", "Adventure"],
    "Sci-Fi & Fantasy": ["Science Fiction", "Fantasy"],
    "War & Politics": ["War"],
}


def canon_genres(genres: Sequence[str]) -> List[str]:
    out: List[str] = []
    for g in genres:
        for x in GENRE_ALIASES.get(g, [g]):
            if x not in out:
                out.append(x)
    return out


@dataclass
class TitleFrame:
    keys: List[MediaKey]
    index: Dict[MediaKey, int]
    genres: List[str]
    G: sparse.csr_matrix          # titles × genres, binary
    quality: np.ndarray           # Bayesian-shrunk vote_average
    lift: np.ndarray              # quality minus what genre/decade/medium predict
    log_votes: np.ndarray
    year: np.ndarray              # nan when unknown
    dark: np.ndarray
    light: np.ndarray
    youth: np.ndarray
    franchise: np.ndarray
    tv: np.ndarray
    non_english: np.ndarray
    runtime_z: np.ndarray         # vs the title's own genres; nan for tv / unknown
    budget_z: np.ndarray          # log budget vs same-decade movies; nan when unknown
    tones: List[str]
    tone: sparse.csr_matrix       # titles × tones, binary
    topics: np.ndarray            # titles × K, L2-normalised (zero row = no keywords)
    topic_terms: List[List[tuple]]  # per topic: [(keyword, weight), ...]
    overview: Optional[np.ndarray]  # titles × D, L2-normalised, nan rows when missing
    rating_mean: float
    rating_std: float
    hit_threshold: float


def _bayes(avg: np.ndarray, votes: np.ndarray, prior_votes: float) -> tuple:
    has = votes > 0
    if has.any():
        c = float(np.average(avg[has], weights=np.log1p(votes[has])))
    else:
        c = 6.5
    m = prior_votes
    q = (votes * avg + m * c) / (votes + m)
    return q, c


def _residualise(q: np.ndarray, G: sparse.csr_matrix, decade: np.ndarray,
                 tv: np.ndarray, weights: np.ndarray, alpha: float = 3.0) -> np.ndarray:
    """q minus a ridge fit on genres + decade + medium.

    What is left over is quality the genre and era don't explain: a
    horror film at 7.4 is a bigger deal than a documentary at 7.4.
    """
    decs = sorted({int(d) for d in decade if not np.isnan(d)})
    D = np.zeros((len(q), len(decs) + 1))
    for i, d in enumerate(decade):
        if np.isnan(d):
            D[i, -1] = 1.0
        else:
            D[i, decs.index(int(d))] = 1.0
    X = np.hstack([G.toarray(), D, tv[:, None]])
    mu = np.average(q, weights=weights)
    y = q - mu
    Xw = X * np.sqrt(weights)[:, None]
    yw = y * np.sqrt(weights)
    beta = np.linalg.solve(Xw.T @ Xw + alpha * np.eye(X.shape[1]), Xw.T @ yw)
    return y - X @ beta


def _topics(keys: List[MediaKey], cat: Catalog, n_topics: int, min_df: int,
            max_df: float, seed: int) -> tuple:
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfTransformer

    vocab: Dict[str, int] = {}
    df: Dict[str, int] = {}
    docs: List[List[str]] = []
    for k in keys:
        kws = sorted({w for w in cat.titles[k].keywords
                      if w not in META_KEYWORD_STOPWORDS and w not in TONE_KEYWORDS})
        docs.append(kws)
        for w in kws:
            df[w] = df.get(w, 0) + 1
    n = len(keys)
    for w, c in sorted(df.items()):
        if c >= min_df and c <= max_df * n:
            vocab[w] = len(vocab)
    if len(vocab) < 8:
        return np.zeros((n, 0)), []
    rows, cols = [], []
    for i, kws in enumerate(docs):
        for w in kws:
            j = vocab.get(w)
            if j is not None:
                rows.append(i)
                cols.append(j)
    M = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, len(vocab)))
    tfidf = TfidfTransformer(sublinear_tf=True).fit_transform(M)
    k = int(min(n_topics, max(2, len(vocab) // 8), max(2, n // 10)))
    nmf = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=800)
    W = nmf.fit_transform(tfidf)
    H = nmf.components_
    inv = {j: w for w, j in vocab.items()}
    terms = []
    for t in range(k):
        top = np.argsort(-H[t])[:8]
        tot = H[t, top].sum() or 1.0
        terms.append([(inv[j], round(float(H[t, j] / tot), 4)) for j in top if H[t, j] > 0])
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    W = np.divide(W, norms, out=np.zeros_like(W), where=norms > 0)
    return W, terms


def build_title_frame(cat: Catalog, prior_votes: float = 150.0, n_topics: int = 32,
                      min_df: int = 3, max_df: float = 0.15, seed: int = 0) -> TitleFrame:
    keys = sorted(cat.titles)
    idx = {k: i for i, k in enumerate(keys)}
    titles = [cat.titles[k] for k in keys]
    n = len(keys)

    cg = [canon_genres(t.genres) for t in titles]
    genres = sorted({g for gs in cg for g in gs})
    gi = {g: j for j, g in enumerate(genres)}
    r, c = [], []
    for i, gs in enumerate(cg):
        for g in gs:
            r.append(i)
            c.append(gi[g])
    G = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, len(genres)))

    avg = np.array([t.vote_average for t in titles], dtype=float)
    votes = np.array([t.vote_count for t in titles], dtype=float)
    q, _ = _bayes(avg, votes, prior_votes)
    year = np.array([t.year if t.year else np.nan for t in titles], dtype=float)
    decade = np.floor(year / 10.0) * 10.0
    tv = np.array([t.media_type == "tv" for t in titles], dtype=float)
    w = np.log1p(votes) + 0.1
    lift = _residualise(q, G, decade, tv, w)

    def share(s) -> np.ndarray:
        return np.array([float(bool(set(gs) & s)) for gs in cg])

    runtime = np.array([t.runtime if (t.runtime and t.media_type == "movie") else np.nan
                        for t in titles], dtype=float)
    runtime_z = np.full(n, np.nan)
    for g in genres:  # z within each genre, then mean over the title's genres
        rows = [i for i, gs in enumerate(cg) if g in gs and not np.isnan(runtime[i])]
        if len(rows) < 5:
            continue
        v = runtime[rows]
        sd = v.std() or 1.0
        z = (v - v.mean()) / sd
        for i, zz in zip(rows, z):
            runtime_z[i] = zz if np.isnan(runtime_z[i]) else runtime_z[i] + zz
    counts = np.array([max(1, sum(1 for g in gs if g in genres)) for gs in cg])
    runtime_z = runtime_z / counts

    budget = np.array([np.log(t.budget) if (t.budget and t.budget > 10_000) else np.nan
                       for t in titles], dtype=float)
    budget_z = np.full(n, np.nan)
    for d in np.unique(decade[~np.isnan(decade)]):
        rows = np.where((decade == d) & ~np.isnan(budget))[0]
        if len(rows) >= 5:
            v = budget[rows]
            budget_z[rows] = (v - v.mean()) / (v.std() or 1.0)

    topics, terms = _topics(keys, cat, n_topics, min_df, max_df, seed)

    tones = sorted({kw for t in titles for kw in t.keywords if kw in TONE_KEYWORDS})
    ti = {w: j for j, w in enumerate(tones)}
    tr, tc = [], []
    for i, t in enumerate(titles):
        for kw in set(t.keywords):
            j = ti.get(kw)
            if j is not None:
                tr.append(i)
                tc.append(j)
    tone = sparse.csr_matrix((np.ones(len(tr)), (tr, tc)), shape=(n, len(tones)))

    dim = cat.overview_dim()
    overview = None
    if dim:
        overview = np.full((n, dim), np.nan, dtype=np.float32)
        for i, t in enumerate(titles):
            if t.overview_vec is not None and t.overview_vec.shape[0] == dim:
                v = t.overview_vec
                nv = np.linalg.norm(v)
                if nv > 0:
                    overview[i] = v / nv

    return TitleFrame(
        keys=keys, index=idx, genres=genres, G=G, quality=q, lift=lift,
        log_votes=np.log1p(votes), year=year,
        dark=share(DARK_GENRES), light=share(LIGHT_GENRES), youth=share(YOUTH_GENRES),
        franchise=np.array([float(t.collection_id is not None) for t in titles]),
        tv=tv,
        non_english=np.array([float(bool(t.language) and t.language != "en")
                              for t in titles]),
        runtime_z=runtime_z, budget_z=budget_z, tones=tones, tone=tone,
        topics=topics, topic_terms=terms,
        overview=overview,
        rating_mean=float(np.average(q, weights=w)),
        rating_std=float(np.sqrt(np.average((q - np.average(q, weights=w)) ** 2, weights=w))),
        hit_threshold=float(np.quantile(q, 0.8)) if n else 0.0,
    )
