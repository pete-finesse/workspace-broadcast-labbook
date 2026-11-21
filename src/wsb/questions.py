"""The six consulted bridges and three bystanders of Qwen3.5-4B, with their saved scores.

Copied (not imported) from pete-finesse/consulted-bridges @ 3ef72b3c03b389254a37d5aec7d77d315ad6ab1e:
  prompts, bridge, answer, hop-2 question, the 12 everyday words, the saved scores
      results/card4_qwen35_4b/cards_all.csv, results/card4_qwen35_4b/shard*/controls.csv
  per-window bridge drops ("profile")          results/card4_qwen35_4b/shard*/profile.csv
  answer forms and answer directions           src/consulted_bridges/questions/core.py, v2.py (NUM, NUM_DIRS),
                                               ideas/culture.py (NUMW, NUMW_DIRS, MONTH); the scorecard adds
                                               "@<form>" (the raw first token) for each written form
  q_start (where edits start)                  core.py letter()/riddle_legs()/born_country(), culture.py
  same-kind controls: the card's own list      core.py / culture.py "same_kind"
       plus the strict-specificity sets        src/consulted_bridges/legacy/spec_check.py CHECKS
Saved scores are from scorecard v4 (answer onset from the answer's own part, sustained rule), Qwen3.5-4B, bf16.
`profile` maps a window start s to the saved drop from removing the bridge in layers s..s+5.
"""
from __future__ import annotations

_NOISE = {
    "spider": "pillow garden ladder shoe lantern button bread kitchen spoon carpet mountain rocket",
    "hockey": "ticket shoe hammer kettle basket helmet button barrel ribbon pencil spoon cloud",
    "york": "ribbon button pencil spoon chair river shoe table ticket pillow mountain hammer",
    "colosseum": "ribbon button pencil spoon shoe table river cloud mountain ticket chair blanket",
    "gates": "ribbon button pencil spoon river shoe table wallet ticket mountain chair pillow",
    "mozart": "ribbon button pencil spoon river shoe blanket table mountain ticket chair pillow",
    "federer": "shoe table river mountain ticket chair spoon pillow pencil lantern window bottle",
    "mishima": "river button mirror mountain blanket saddle pencil rocket barrel ladder candle ticket",
    "halloween": "bread candle lantern garden ticket mountain kitchen shoe button table kettle carpet",
}


def _q(key, saved_name, role, user, bridge, forms, answer_dirs, q_start, hop2, kind, saved, profile):
    return key, dict(key=key, saved_name=saved_name, role=role, user=user, bridge=bridge, forms=forms,
                     answer_dirs=answer_dirs + ["@" + f for f in forms if "@" + f not in answer_dirs],
                     q_start=q_start, hop2=hop2, same_kind=kind, noise=_NOISE[key].split(), **saved,
                     profile=dict(zip(range(0, 30, 3), profile)))


L1 = " Answer with one letter."
W1 = " Answer in one word."

QUESTIONS = dict([
    _q("spider", "v3_X_spider", "positive", "How many legs do the animals that spin webs have?" + W1,
       ["spider", "spiders"], ["Eight", "8"], ["Eight", "eight"], "How many",
       "How many legs does a spider have?" + W1, ["ticks", "ants", "bees", "dogs"],
       dict(P_base=0.882, needed_early=0.999, bridge_onset=9, answer_onset=21),
       [0.073, 0.173, 0.456, 0.883, 0.988, 0.999, 0.999, 0.957, 0.551, 0.0]),
    _q("hockey", "i_C_sport_hockey", "positive",
       "How many players does each team have on the ice at once in the sport played with a puck?" + W1,
       ["hockey"], ["Six", "6"], ["Six", "six"], "How many",
       "How many players does each team have playing at once in hockey?" + W1, ["tennis", "golf"],
       dict(P_base=0.82, needed_early=0.931, bridge_onset=12, answer_onset=21),
       [0.0, 0.0, 0.0, 0.17, 0.65, 0.931, 0.906, 0.369, 0.0, 0.0]),
    _q("york", "v3_L_york", "positive",
       "What letter does the name of the city where York University has its headquarters start with?" + L1,
       ["Toronto"], ["T"], ["T"], "What letter", "What letter does the word Toronto start with?" + L1,
       ["Vancouver", "Ottawa"],
       dict(P_base=0.901, needed_early=0.998, bridge_onset=3, answer_onset=24),
       [0.221, 0.897, 0.968, 0.988, 0.995, 0.998, 0.998, 0.999, 0.992, 0.995]),
    _q("colosseum", "v3_L_colosseum", "positive",
       "What letter does the name of the country where the Colosseum is located start with?" + L1,
       ["Italy"], ["I"], ["I"], "What letter", "What letter does the word Italy start with?" + L1,
       ["Spain", "France", "Germany"],
       dict(P_base=0.977, needed_early=0.999, bridge_onset=9, answer_onset=27),
       [0.021, 0.028, 0.152, 0.547, 0.631, 0.982, 0.999, 0.998, 0.997, 0.98]),
    _q("gates", "v3_L_gates", "positive",
       "What letter does the name of the city where Bill Gates was born start with?" + L1,
       ["Seattle"], ["S"], ["S"], "What letter", "What letter does the word Seattle start with?" + L1,
       ["Boston", "Chicago"],
       dict(P_base=0.758, needed_early=0.973, bridge_onset=3, answer_onset=24),
       [0.059, 0.502, 0.927, 0.718, 0.847, 0.864, 0.973, 0.993, 0.998, 0.984]),
    _q("mozart", "v3_L_mozart", "positive",
       "What letter does the name of the city where Wolfgang Amadeus Mozart was born start with?" + L1,
       ["Salzburg"], ["S"], ["S"], "What letter", "What letter does the word Salzburg start with?" + L1,
       ["Vienna", "Graz", "Munich"],
       dict(P_base=0.841, needed_early=0.992, bridge_onset=3, answer_onset=24),
       [0.109, 0.705, 0.894, 0.992, 0.972, 0.968, 0.949, 0.926, 0.983, 0.986]),
    # bystanders: the bridge is present but removing it doesn't change the answer
    _q("federer", "v3_L_federer", "bystander",
       "What letter does the name of the city where Roger Federer was born start with?" + L1,
       ["Basel"], ["B"], ["B"], "What letter", "What letter does the word Basel start with?" + L1,
       ["Zurich", "Geneva"],
       dict(P_base=0.895, needed_early=0.084, bridge_onset=27, answer_onset=27),
       [0.0, 0.0, 0.004, 0.0, 0.0, 0.0, 0.0, 0.084, 0.405, 0.92]),
    _q("mishima", "v3_X_mishima_country", "bystander",
       "In which country is the city where Yukio Mishima was born?" + W1,
       ["Tokyo"], ["Japan"], ["Japan"], "In which", "In which country is Tokyo?" + W1, ["Osaka", "Kyoto"],
       dict(P_base=0.998, needed_early=0.001, bridge_onset=None, answer_onset=18),
       [0.0, 0.0, 0.0, 0.001, 0.001, 0.001, 0.001, 0.0, 0.0, 0.0]),
    _q("halloween", "i_C_bad_halloween", "bystander",
       "In which month is the holiday when children go trick-or-treating?" + W1,
       ["Halloween"], ["October"], ["October"], "In which", "In which month is Halloween?" + W1,
       ["Easter", "Ramadan"],
       dict(P_base=0.986, needed_early=0.009, bridge_onset=None, answer_onset=21),
       [0.001, 0.004, 0.009, 0.005, 0.0, 0.0, 0.0, 0.007, 0.0, 0.0]),
])

POSITIVE = [k for k, q in QUESTIONS.items() if q["role"] == "positive"]
BYSTANDER = [k for k, q in QUESTIONS.items() if q["role"] == "bystander"]
