"""HackReview-Bench: labeled claim-execution-mismatch data by controlled injection.

Take a clean seed repo where a dependency is genuinely used (gold = SUP) and inject a
controlled defect that makes the claim false (gold = CEM). Labels are known by construction,
which is what makes this the evolve fuel for the self-improvement gate-swap (M5) and a
labeled test of the grounder + baselines.
"""
