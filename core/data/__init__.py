"""Data acquisition / persistence layer.

Tushare Pro is the primary source, akshare is the fallback, and a deterministic
synthetic generator (``SampleLoader``) backs the no-API / CI mode.
"""

from core.data.akshare_client import AkshareClient  # noqa: F401
from core.data.ingest import IngestService  # noqa: F401
from core.data.sample_loader import SampleLoader  # noqa: F401
from core.data.tushare_client import TushareClient  # noqa: F401
