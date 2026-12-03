"""Exception hierarchy.

Every failure the engine can raise for bad *input* derives from
:class:`BondEngineError`, so the batch driver can quarantine a single bad row
without aborting the whole run.
"""


class BondEngineError(ValueError):
    """Base class for all input / domain errors."""


class ConventionError(BondEngineError):
    """Unknown or incompletely specified market convention."""


class TermSheetError(BondEngineError):
    """Term sheet is internally inconsistent (e.g. maturity before issue)."""


class SettlementError(BondEngineError):
    """Settlement date outside the life of the bond."""


class SolverError(BondEngineError):
    """Yield / spread solver could not bracket or converge."""


class MarketDataError(BondEngineError):
    """Malformed market data (curve, quotes)."""
