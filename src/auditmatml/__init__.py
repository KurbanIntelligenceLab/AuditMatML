"""AuditMatML: certified materials and molecular discovery by auditing ML predictions."""

from .benchmark import ADOPTED, LEGACY_ADOPTED, Protocol, conformal_bh, leaderboard, simulate_campaign
from .designs import lcb_score
from .harness import BiFidelityMeteredOracle, LadderGuard, MeteredOracle, method_auditmatml
from .selection import wcs

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "ADOPTED",
    "LEGACY_ADOPTED",
    "Protocol",
    "MeteredOracle",
    "BiFidelityMeteredOracle",
    "LadderGuard",
    "method_auditmatml",
    "conformal_bh",
    "wcs",
    "lcb_score",
    "simulate_campaign",
    "leaderboard",
]
