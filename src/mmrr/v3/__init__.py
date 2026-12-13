"""V3 short-video recommender: shared user model, multi-route retrieval, ranker and slate.

Layout follows the V3 design document (section 12). Every artifact format lives in
``mmrr.v3.contracts``; every path comes from ``mmrr.v3.paths``. V1/V2 modules stay frozen
and are only imported, never edited, so V2 remains available as the fallback.
"""

SCHEMA_VERSION = 1
SEEDS = (2025, 2026, 2027)
FOLDS = 5
