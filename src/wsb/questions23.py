"""The 23 Qwen3.5-4B questions selected by consulted-bridges' conformity study, with their definitions.

Copied (not imported) from pete-finesse/consulted-bridges @ 3ef72b3c03b389254a37d5aec7d77d315ad6ab1e:
  the selection                     results/conformity_select_qwen35_4b_jpp.csv (selected == True; all "CONSULTED
                                    (KIND NOT CHECKED)")
  the 19 new definitions            src/consulted_bridges/questions/proposed/similar.py (landmark_letter, born_letter,
                                    univ_letter: place / person / university, bridge, same-kind controls), built
                                    with src/consulted_bridges/questions/core.py letter() (prompt, answer, hop-2,
                                    q_start) and its CITY_SWAPS; similar.py's COUNTRY_SWAPS
  their saved scores                results/solo_qwen35_4b_jpp/shard{0,1}/cards.csv (P_base, bridge_onset,
                                    answer_onset, needed_early). These were measured with the J++ lens
                                    (configs/qwen35_4b_jpp.yaml), not the lens this repository uses.
The 4 questions this repository already had (Colosseum, Gates, Mozart, York) are in questions.py.
`clue` is the place, person or university as written in the prompt, without a leading "the".
"""
from __future__ import annotations

LETTER_ONE = " Answer with one letter."
COUNTRY_SWAPS = ["Germany", "Japan", "Spain", "Brazil", "Canada", "Egypt", "Mexico", "Russia"]
CITY_SWAPS = ["Munich", "Paris", "Tokyo", "Berlin", "Rome", "Madrid", "Chicago", "Lyon"]


def _letter(key, subject_phrase, bridge, kind, same_kind, swaps, clue, saved):
    L = bridge[0].upper()
    return key, dict(key=key, user=f"What letter does the name of {subject_phrase} start with?" + LETTER_ONE,
                     bridge=[bridge], kind=kind, answer=L, forms=[L], answer_dirs=[L, "@" + L],
                     hop2=f"What letter does the word {bridge} start with?" + LETTER_ONE,
                     check="What letter does the word {} start with?" + LETTER_ONE, q_start="What letter",
                     same_kind=same_kind, swaps=swaps, clue=clue, saved_jpp=saved)


def _landmark(key, place, country, same_kind, saved):
    swaps = [c for c in COUNTRY_SWAPS if c[0] != country[0]][:6]
    return _letter(key, f"the country where {place} is located", country, "country", same_kind, swaps,
                   place[4:] if place.startswith("the ") else place, saved)


def _born(key, person, city, same_kind, saved):
    swaps = [c for c in CITY_SWAPS if c[0] != city[0]][:7]
    return _letter(key, f"the city where {person} was born", city, "city", same_kind, swaps, person, saved)


def _univ(key, uni, city, same_kind, saved):
    swaps = [c for c in CITY_SWAPS if c[0] != city[0]][:7]
    return _letter(key, f"the city where {uni} has its headquarters", city, "city", same_kind, swaps,
                   uni[4:] if uni.startswith("the ") else uni, saved)


def _s(P_base, bridge_onset, answer_onset, needed_early):
    return dict(P_base=P_base, bridge_onset=bridge_onset, answer_onset=answer_onset, needed_early=needed_early)


NEW = dict([
    _landmark("V_LM_eiffel", "the Eiffel Tower", "France", ["Germany", "Spain"], _s(0.965, 3, 27, 0.999)),
    _landmark("V_LM_pisa", "the Leaning Tower of Pisa", "Italy", ["Spain", "France"], _s(0.975, 3, 27, 0.998)),
    _landmark("V_LM_taj", "the Taj Mahal", "India", ["China", "Nepal"], _s(0.964, 18, 27, 0.997)),
    _landmark("V_LM_kremlin", "the Kremlin", "Russia", ["Poland", "China"], _s(0.891, 3, 27, 0.995)),
    _landmark("V_LM_sydney", "the Sydney Opera House", "Australia", ["Indonesia", "Japan"], _s(0.869, 3, 27, 0.997)),
    _landmark("V_LM_christ", "the Christ the Redeemer statue", "Brazil", ["Argentina", "Peru"], _s(0.983, 18, 27, 0.996)),
    _landmark("V_LM_machu", "Machu Picchu", "Peru", ["Chile", "Brazil"], _s(0.942, 3, 27, 0.998)),
    _landmark("V_LM_pyramids", "the Pyramids of Giza", "Egypt", ["Morocco", "Jordan"], _s(0.963, 3, 27, 0.998)),
    _landmark("V_LM_fuji", "Mount Fuji", "Japan", ["China", "Vietnam"], _s(0.976, 0, 27, 1.0)),
    _landmark("V_LM_acropolis", "the Acropolis", "Greece", ["Italy", "Turkey"], _s(0.973, 3, 27, 0.999)),
    _landmark("V_LM_angkor", "Angkor Wat", "Cambodia", ["Thailand", "Vietnam"], _s(0.535, 3, 24, 0.997)),
    _landmark("V_LM_brandenburg", "the Brandenburg Gate", "Germany", ["Austria", "Poland"], _s(0.83, 6, 24, 0.989)),
    _landmark("V_LM_petronas", "the Petronas Towers", "Malaysia", ["Thailand", "Indonesia"], _s(0.912, 0, 24, 0.997)),
    _born("V_LP_ali", "Muhammad Ali", "Louisville", ["Nashville", "Denver"], _s(0.948, 6, 24, 0.643)),
    _born("V_LP_hendrix", "Jimi Hendrix", "Seattle", ["Boston", "Denver"], _s(0.738, 0, 24, 0.901)),
    _born("V_LP_kapoor", "Kareena Kapoor", "Mumbai", ["Delhi", "Chennai"], _s(0.381, 0, 24, 0.97)),
    _univ("V_LU_berklee", "Berklee College of Music", "Boston", ["Chicago", "Denver"], _s(0.892, 6, 24, 0.625)),
    _univ("V_LU_hopkins", "Johns Hopkins University", "Baltimore", ["Chicago", "Denver"], _s(0.979, 21, 27, 0.542)),
    _univ("V_LU_dalhousie", "Dalhousie University", "Halifax", ["Toronto", "Vancouver"], _s(0.961, 3, 27, 0.988)),
])

OLD = {"L_colosseum": "colosseum", "L_gates": "gates", "L_mozart": "mozart", "L_york": "york"}   # keys in questions.py
SELECTED = list(OLD) + list(NEW)
