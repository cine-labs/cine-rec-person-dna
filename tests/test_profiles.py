import json

import numpy as np

from cine_rec_person_dna.profiles import (
    QUALITY_FIELDS,
    STYLE_AXES,
    Config,
    build_profiles,
    describe,
)


def row(dna, pid, role="director"):
    return dna.profiles.index[(pid, role)]


def test_min_credits(cat):
    p = build_profiles(cat, Config(min_credits=4))
    assert (9001, "director") in p.index
    assert (9004, "director") not in p.index     # 3 films
    p3 = build_profiles(cat, Config(min_credits=3))
    assert (9004, "director") in p3.index


def test_shrinkage_keeps_three_lucky_films_below_a_career(dna):
    q = dna.profiles.quality["score"]
    one_hit, auteur = row(dna, 9004), row(dna, 9001)
    # three 9.5s on 12 votes each are mostly prior, not proof
    assert q[one_hit] < 8.0
    assert q[auteur] > 7.0


def test_quality_fields_are_finite(dna):
    for f in QUALITY_FIELDS:
        assert np.all(np.isfinite(dna.profiles.quality[f])), f
    c = dna.profiles.quality["consistency"]
    assert np.all((c >= 0) & (c <= 1))
    assert np.all(dna.profiles.quality["hit_rate"] <= 1.0 + 1e-9)


def test_similar_style_finds_the_twin(dna):
    near = dna.similar(9001, role="director", k=3)
    assert near[0]["person_id"] == 9003
    far = {n["person_id"]: n["similarity"] for n in dna.similar(9002, role="director", k=5)}
    assert far.get(9003, 0) < near[0]["similarity"]


def test_style_axes_tell_them_apart(dna):
    p = dna.profiles
    a, b = row(dna, 9001), row(dna, 9002)
    dark, youth, runtime = (STYLE_AXES.index(x) for x in ("dark", "youth", "runtime"))
    assert p.style[a, dark] > p.style[b, dark]
    assert p.style[b, youth] > p.style[a, youth]
    assert p.style[a, runtime] > p.style[b, runtime]


def test_style_is_zscored_within_role(dna):
    p = dna.profiles
    for role in ("director", "actor"):
        rows = [i for i, (_, r) in enumerate(p.people) if r == role]
        assert abs(p.style[rows].mean(axis=0)).max() < 0.5


def test_focus_not_biased_by_career_length(dna):
    p = dna.profiles
    f = STYLE_AXES.index("focus")
    raw = p.style_raw[:, f]
    assert np.nanmax(raw) <= 1.0 + 1e-9 and np.nanmin(raw) >= 0.0


def test_partners_and_loyalty(dna):
    p = dna.profiles
    a = row(dna, 9001)
    partners = dict(p.partners[a])
    assert partners.get(501) == 8 and partners.get(601) == 8
    loyalty = p.style_raw[a, STYLE_AXES.index("loyalty")]
    assert loyalty == 1.0


def test_genre_rows_are_unit_and_readable(dna):
    p = dna.profiles
    norms = np.linalg.norm(p.genre, axis=1)
    assert np.allclose(norms[norms > 0], 1.0)
    d = describe(p, row(dna, 9002))
    assert {g["genre"] for g in d["taste"]["genres"][:2]} == {"Animation", "Family"}
    assert 0.0 <= d["taste"]["versatility"] <= 1.0
    json.dumps(d)                      # plain JSON, nothing numpy-typed


def test_deterministic(cat):
    a = build_profiles(cat)
    b = build_profiles(cat)
    assert np.allclose(a.topic, b.topic) and np.allclose(a.style, b.style)
