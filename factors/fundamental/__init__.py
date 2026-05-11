"""Fundamental factors (value/quality/growth) - minimal stubs.

Real implementations need financial-statement data which is gated behind a
paid Tushare tier; here we expose simple proxies from the OHLCV table so the
pipeline can still demonstrate fundamental neutralisation.
"""

from factors.fundamental.value import EPbyMcap  # noqa: F401
