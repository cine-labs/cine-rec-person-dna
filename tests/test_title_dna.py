import numpy as np

from cine_rec_person_dna import PersonDNA
from cine_rec_person_dna.title_dna import DEFAULT_SIDE_WEIGHTS, SIDES, nearest_titles


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n else v


def test_embedding_cosine_is_weighted_mean_of_sides(dna):
    t = dna.titles
    E, has = t.embedding()
    i, j = [k for k in range(len(t.keys)) if has[k]][:2]
    expect = sum(DEFAULT_SIDE_WEIGHTS[s] * float(_unit(t.side(s)[i]) @ _unit(t.side(s)[j]))
                 for s in SIDES)
    # the whole-vector normalisation only rescales when a side is missing
    norm_i = np.sqrt(sum(DEFAULT_SIDE_WEIGHTS[s] for s in SIDES if np.any(t.side(s)[i])))
    norm_j = np.sqrt(sum(DEFAULT_SIDE_WEIGHTS[s] for s in SIDES if np.any(t.side(s)[j])))
    assert np.isclose(float(E[i] @ E[j]), expect / (norm_i * norm_j), atol=1e-5)


def test_titles_with_nobody_profiled_get_no_vector(cat, dna):
    _, has = dna.titles.embedding()
    filler = [i for i, k in enumerate(dna.titles.keys)
              if cat.titles[k].title.startswith("Filler")]
    assert not has[filler].any()


def test_nearest_titles_stay_with_the_same_maker(cat, dna):
    key = next(k for k, t in cat.titles.items() if t.title == "Dark Auteur 0")
    top = [cat.titles[k].title for k, _ in nearest_titles(dna.titles, key, 5)]
    assert all(t.startswith("Dark Auteur") for t in top[:5])


def test_lead_ids(cat, dna):
    key = next(k for k, t in cat.titles.items() if t.title == "Family Maker 0")
    leads = dna.titles.lead_ids[dna.titles.index[key]]
    assert len(leads) == 3 and all(2001 <= x <= 2006 for x in leads)


def test_save_load_roundtrip(dna, tmp_path):
    dna.save(tmp_path)
    back = PersonDNA.load(tmp_path)
    assert back.profiles.people == dna.profiles.people
    assert np.allclose(back.profiles.style, dna.profiles.style)
    assert np.allclose(back.titles.embedding()[0], dna.titles.embedding()[0])
    assert back.show(9001, role="director")[0] == dna.show(9001, role="director")[0]
    assert back.similar(9001, role="director", k=2) == dna.similar(9001, role="director", k=2)
    assert (tmp_path / "profiles.jsonl").read_text().count("\n") == len(dna.profiles)
