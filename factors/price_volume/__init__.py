"""22 price-volume factors.

Categories
----------
- Momentum (5)        : 5d / 20d / 60d / 120d / 252d return.
- Reversal (3)        : 1d / 5d short-term reversal, overnight-vs-intraday.
- Volatility (3)      : 20d / 60d std, parkinson HL volatility.
- Volume / liquidity (4): 20d turnover, amihud illiquidity, 20d volume volatility, money-flow ratio.
- Trend / range (4)   : MACD diff, RSI(14), 20d Bollinger %B, 60d max-drawdown.
- Microstructure (3)  : intraday range, gap, kurtosis(20d returns).
"""

from factors.price_volume.liquidity import (
    AmihudIlliq,
    MoneyFlowRatio,
    Turnover20,
    VolVol20,
)
from factors.price_volume.mean_reversion import (
    OvernightReturn,
    Rev1d,
    Rev5d,
)
from factors.price_volume.microstructure import (
    Gap,
    IntradayRange,
    Kurt20,
)
from factors.price_volume.momentum import (
    Mom5,
    Mom20,
    Mom60,
    Mom120,
    Mom252,
)
from factors.price_volume.trend import (
    RSI14,
    BBpct20,
    MACDDiff,
    MaxDD60,
)
from factors.price_volume.volatility import (
    ParkinsonVol,
    Vol20,
    Vol60,
)

PRICE_VOLUME_FACTORS = [
    Mom5(), Mom20(), Mom60(), Mom120(), Mom252(),
    Rev1d(), Rev5d(), OvernightReturn(),
    Vol20(), Vol60(), ParkinsonVol(),
    Turnover20(), AmihudIlliq(), VolVol20(), MoneyFlowRatio(),
    MACDDiff(), RSI14(), BBpct20(), MaxDD60(),
    IntradayRange(), Gap(), Kurt20(),
]

# Sanity check: exactly 22 factors as the CV claims.
assert len(PRICE_VOLUME_FACTORS) == 22, f"expected 22 factors, got {len(PRICE_VOLUME_FACTORS)}"
