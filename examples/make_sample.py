"""Regenerate examples/sample_demo.md from cre's bundled demo catalog.

    python examples/make_sample.py path/to/cine-rec-engine/demo/data/titles.jsonl.gz
"""

import sys
from pathlib import Path

from cine_rec_person_dna import build, load_jsonl
from cine_rec_person_dna.title_dna import nearest_titles

PEOPLE = [
    ("Christopher Nolan", "director"), ("Hayao Miyazaki", "director"),
    ("Akira Kurosawa", "director"), ("Quentin Tarantino", "director"),
    ("Martin Scorsese", "director"), ("Hans Zimmer", "composer"),
    ("Joe Hisaishi", "composer"), ("Roger Deakins", "dp"),
    ("Tom Hanks", "actor"), ("Michael Caine", "actor"),
]
TITLES = ["Spirited Away", "The Godfather", "Inception", "Seven Samurai"]


def fmt_profile(d: dict, near: list) -> str:
    q = d["quality"]
    lines = [f"### {d['name']} ({d['role']}, {d['credits']} credits, "
             f"{d['years'][0]}–{d['years'][1]})", ""]
    lines.append(f"- **Quality:** score {q['score']:.2f}, lift {q['lift']:+.2f}, "
                 f"consistency {q['consistency']:.2f}, trajectory {q['trajectory']:+.2f}/decade, "
                 f"reach {q['reach']:+.2f}, niche {q['niche']:+.2f}, "
                 f"hit rate {q['hit_rate']:.0%}")
    g = ", ".join(f"{x['genre']} {x['share']:.0%} (x{x['vs_catalog']})"
                  for x in d["taste"]["genres"])
    lines.append(f"- **Genres:** {g}; versatility {d['taste']['versatility']:.2f}")
    if d["taste"]["tones"]:
        tones = d["taste"]["tones"]
        lines.append("- **Tone:** " + ", ".join(
            f"{t['tone']} {t['share']:.0%} (x{t['vs_catalog']})" for t in tones))
    if d["taste"]["themes"]:
        lines.append("- **Themes:** " + " / ".join(t["topic"] for t in d["taste"]["themes"]))
    ax = d["character"]["axes"]
    top = sorted(ax.items(), key=lambda kv: -abs(kv[1]))[:5]
    lines.append("- **Character (z vs same role):** "
                 + ", ".join(f"{k} {v:+.1f}" for k, v in top))
    if d["circle"]:
        lines.append("- **Circle:** " + ", ".join(f"{c['name']} ({c['shared']})"
                                                for c in d["circle"][:5]))
    lines.append("- **Closest " + d["role"] + "s:** "
                 + ", ".join(f"{n['name']} {n['similarity']:.2f}" for n in near[:5]))
    return "\n".join(lines) + "\n"


def main() -> None:
    src = sys.argv[1]
    cat = load_jsonl(src)
    dna = build(cat)
    out = ["# person_dna on the cre demo catalog", "",
           f"{len(cat)} real TMDB titles (cre `demo/data/titles.jsonl.gz`, full credits), "
           f"{len(dna.profiles)} (person, role) profiles with 3+ credits.", "",
           "The demo catalog is top-rated titles only, so every score is high and the",
           "spread between people is small. Lift and niche are the more telling numbers.",
           "", "## People", ""]
    for name, role in PEOPLE:
        found = dna.show(name, role=role)
        if found:
            out.append(fmt_profile(found[0], dna.similar(name, role=role, k=5)))
    out += ["## Leaderboards (5+ credits)", ""]
    for role, by in (("director", "lift"), ("actor", "lift"), ("composer", "lift"),
                     ("director", "niche")):
        top = dna.rank(role, by=by, min_credits=5, k=5)
        out.append(f"- **{role} by {by}:** "
                   + ", ".join(f"{r['name']} {r[by]:+.2f}" for r in top))
    out += ["", "## Titles closest by who made them", ""]
    for t in TITLES:
        key = next((k for k, v in cat.titles.items() if v.title == t), None)
        if key:
            near = nearest_titles(dna.titles, key, 6)
            out.append(f"- **{t}:** " + ", ".join(cat.titles[k].title for k, _ in near))
    Path(__file__).with_name("sample_demo.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
