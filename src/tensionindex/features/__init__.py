"""Feature construction. Every function here is pure: month-indexed input -> new columns.

Leakage rule (tested in tests/unit/test_features_leakage.py): a feature at month t
may depend on inputs at months < t only, except explicitly contemporaneous columns
listed in ``columns.CONTEMPORANEOUS_EXCL`` which never enter a model.
"""

