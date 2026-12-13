"""WS9 integration and release: per-seed chains, the V3 freeze and the one-time test evaluation.

- ``spec``: ``configs/v3/release.json``, the serving config of each seed's chain and its consistency check;
- ``freeze``: ``frozen_v3.json`` (configs, weights, indexes, data and code hashes) and its verification;
- ``evaluate``: one evaluation path for every declared system (serve chains, single models, V2 replay),
  used for the three-seed validation runs and, once, for the test split.
"""
