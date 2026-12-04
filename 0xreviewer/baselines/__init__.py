"""Capability-ladder baselines (T1 text -> T2 metadata -> T3 read-repo -> T4 execution).

Every baseline is claim-conditioned by construction: it is asked whether a specific
claimed dependency is invoked on the demonstrated path, with the same question across
the ladder, so the flat-curve isolates mechanism, not prompt differences.
"""
