# Replicator notebook (stage replicate)

Clean-room rebuild of champion 0002b20e656a from reports/method_card.md only.
File: candidate.py (six-term closed form, tanh argument clipped to [A_LO, A_HI], literals from card section (d)).

Decisions the card left open:
- None that affect predictions. Formula, term order, literals, clip order and edge cases are all specified.
- Cosmetic only: constant names, loop vs comprehension (no numeric effect).
- Provenance of constants (joint OLS, bounds = train range of a) is not verifiable from the card; not needed, literals used as given, no refit.

Result: lint clean; dev eval E000059 = -0.9927113299048823 (se 0.0655234830320528), identical to stated.
behaviour_twins includes champion 0002b20e656a at correlation 1.0. Verdict: verified (see verdict.json).
