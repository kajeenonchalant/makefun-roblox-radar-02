# Undervisited Radar

`main.py` (Python 3.13, standard library only) reads a snapshot from
`/input/<id>.in` and writes the ranked shortlist of eligible games
(under 25,000 visits) most likely to reach 100,000 visits within 30 days
to `/output/<id>.out` as `{"ranked": [...]}`.

A logistic model over per-game trajectory features (recent level, log-slope,
spike/fade shape, favorites ratio, session length, and the growth a game
still needs) plus platform-wide week features classifies the week
(quiet / normal / viral / dead) and picks the list length that maximises
the expected contest score. Deterministic, no network.
