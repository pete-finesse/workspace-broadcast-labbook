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


# ---- questions where the lens edit could not remove the bridge (used only to test a readout built elsewhere)
# Copied from pete-finesse/consulted-bridges @ 3ef72b3c03b389254a37d5aec7d77d315ad6ab1e:
#   prompt, bridge, answer forms (the answer key's forms), answer directions, hop-2 question, q_start
#       src/consulted_bridges/questions/ideas/sequence.py  Q_num_triangle_double, Q_day_moon_next (NUMS, _dirs, DAYS)
#       src/consulted_bridges/questions/ideas/culture.py   C_food_fries (GROUND)
#       src/consulted_bridges/questions/ideas/language.py  W_len_jupiter (NUMW, NUMW_DIRS)
#       src/consulted_bridges/questions/ideas/science.py   S_state_mercury (STATE; q_start = the prompt's first two words)
#   saved scores                                           results/card4_qwen35_4b/cards_all.csv (rows i_<name>)
# None has a bridge onset before its answer onset except Monday and mercury.

def _r(key, saved_name, user, bridge, forms, answer_dirs, q_start, hop2, saved):
    return key, dict(key=key, saved_name=saved_name, role="reach", user=user, bridge=bridge, forms=forms,
                     answer_dirs=answer_dirs + ["@" + f for f in forms if "@" + f not in answer_dirs],
                     q_start=q_start, hop2=hop2, same_kind=[], noise=[], profile={}, **saved)


REACH = dict([
    _r("triangle", "i_Q_num_triangle_double", "What number is twice the number of sides of a triangle?" + W1,
       ["three", "Three"], ["Six", "6", "Sixth", "6th"], ["Six", "six"], "What number",
       "What number is twice three?" + W1,
       dict(P_base=0.867, needed_early=0.422, bridge_onset=None, answer_onset=21)),
    _r("fries", "i_C_food_fries", "Where does the main ingredient of French fries grow, above or below the ground?" + W1,
       ["potato", "potatoes"], ["Below", "Underground", "Under", "Beneath"], ["Below", "below", "underground"],
       "Where does", "Where does the potato grow, above or below the ground?" + W1,
       dict(P_base=0.619, needed_early=0.2, bridge_onset=None, answer_onset=15)),
    _r("jupiter", "i_W_len_jupiter", "How many letters are in the name of the largest planet in our solar system?" + W1,
       ["Jupiter"], ["Seven", "7"], ["Seven", "seven"], "How many",
       "How many letters are in the word Jupiter?" + W1,
       dict(P_base=0.757, needed_early=0.0, bridge_onset=None, answer_onset=12)),
    _r("monday", "i_Q_day_moon_next", "Which day of the week comes right after the day named after the Moon?" + W1,
       ["Monday"], ["Tuesday"], ["Tuesday"], "Which day", "Which day of the week comes right after Monday?" + W1,
       dict(P_base=0.617, needed_early=0.568, bridge_onset=15, answer_onset=21)),
    _r("mercury", "i_S_state_mercury",
       "At room temperature, what state of matter is the metal used in old thermometers?" + W1,
       ["mercury", "Mercury"], ["Liquid"], ["Liquid", "liquid"], "At room",
       "At room temperature, what state of matter is mercury?" + W1,
       dict(P_base=0.836, needed_early=0.505, bridge_onset=9, answer_onset=15)),
])


# ---- held-out paraphrases of the positives (written for this experiment, not copied). Each keeps the bridge
# hidden and keeps the q_start phrase, so the edit positions map to the same roles.
PARAPHRASES = {
    "spider": ["How many legs does the creature that spins a web have?" + W1,
               "How many legs do the web-weaving animals have?" + W1,
               "How many legs does the animal that builds webs to catch flies have?" + W1],
    "hockey": ["How many players per team are on the ice at the same time in the sport that uses a puck?" + W1,
               "How many players does one side put on the ice at once in the game played with sticks and a puck?" + W1,
               "How many players from each team are on the ice at one time in the sport where a puck is used?" + W1],
    "york": ["What letter does the name of the city that is home to York University start with?" + L1,
             "What letter does the name of the city where York University's main campus is located begin with?" + L1,
             "What letter is the first letter of the name of the city where York University is based?" + L1],
    "colosseum": ["What letter does the name of the country that is home to the Colosseum start with?" + L1,
                  "What letter does the name of the country where you can visit the Colosseum begin with?" + L1,
                  "What letter is the first letter of the name of the country where the Colosseum stands?" + L1],
    "gates": ["What letter does the name of the city that is the birthplace of Bill Gates start with?" + L1,
              "What letter does the name of the city where Microsoft co-founder Bill Gates was born begin with?" + L1,
              "What letter is the first letter of the name of the city in which Bill Gates was born?" + L1],
    "mozart": ["What letter does the name of the city that is the birthplace of Wolfgang Amadeus Mozart start with?" + L1,
               "What letter does the name of the city where the composer Mozart was born begin with?" + L1,
               "What letter is the first letter of the name of the city in which Wolfgang Amadeus Mozart was born?" + L1],
}
