"""Multi-agent orchestration layer.

Agents
------
- :class:`agents.data_agent.DataAgent`         - acquire and persist OHLCV + research reports.
- :class:`agents.factor_agent.FactorAgent`     - compute, neutralise and orthogonalise factors.
- :class:`agents.backtest_agent.BacktestAgent` - run the quintile / top-N backtest.
- :class:`agents.report_agent.ReportAgent`     - render a Markdown research note.
- :class:`agents.orchestrator.Orchestrator`    - co-ordinate the four agents.
"""

from agents.backtest_agent import BacktestAgent  # noqa: F401
from agents.data_agent import DataAgent  # noqa: F401
from agents.factor_agent import FactorAgent  # noqa: F401
from agents.orchestrator import Orchestrator  # noqa: F401
from agents.report_agent import ReportAgent  # noqa: F401
