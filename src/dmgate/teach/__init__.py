"""Teaching the models (P4, DESIGN.md §12, 2026-12-13, positions 1 to 4).

The contract writer (compiler) and the target judge learn from their own answers, kept only when a
checker passes them (`check`). `collect` asks the models for several answers per request, checks them,
and asks again with the checker's findings where none passes (repair).

Development data only: the FS/DB benchmark's requests, with the DD and FS families held out during
development (position 4). Never AmPermBench, never AgentDojo.
"""
