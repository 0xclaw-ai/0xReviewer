"""Self-evolution: mine the detector's misses, propose detection probes, accept them only
through an acceptance gate. The M5 gate-swap compares three gate types (execution /
static-score / LLM-opinion); this substrate implements the execution arm and the loop
scaffold without any LLM calls. See tasks/todo.md M5.
"""
