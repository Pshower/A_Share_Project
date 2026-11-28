"""One backtest engine for every strategy the workbench can define.

Three engines grew up separately in ``tools/`` -- CPPI on traded ETF prices (``plan_backtest``),
weight-level allocation arms (``equity_bond_tail``) and the stock-selection book (``e1_topk``).
Their conventions differ on purpose (fill at the close vs the next open, units vs weights), and the
published numbers depend on those conventions.  This package does not average them away: it keeps
each convention as an explicit, named option of one spec, and ``tests/test_engine_parity.py``
pins the new code to the old engines bit for bit before any page may show a number.

    spec.py      the strategy specification: validation and a stable hash
    data.py      price panels for a spec (local caches only, never the network)
    simulate.py  the event loops: share-level allocation, weight-level allocation, selection
    metrics.py   one metric set for every run, plus the multi-start summary
    presets.py   the seven strategies the repository already researched
    runs.py      running a spec, writing results under reports/runs/backtests/, the registry
"""
