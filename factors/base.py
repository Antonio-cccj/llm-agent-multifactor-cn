"""Factor abstract base class.

Each factor takes a long-format OHLCV DataFrame and returns a wide
DataFrame of values indexed by ``trade_date`` with one column per ``ts_code``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FactorOutput:
    """Container for a computed factor.

    Attributes
    ----------
    name
        Factor's stable identifier (used in DB).
    values
        Wide DataFrame: index=trade_date, columns=ts_code, values=float.
    direction
        +1 if higher is better (long-leg), -1 if lower is better (short-leg).
    description
        Human-readable summary used in factor library docs.
    """

    name: str
    values: pd.DataFrame
    direction: int = 1
    description: str = ""


class Factor(ABC):
    """All factors inherit from this class."""

    name: str = "base"
    description: str = ""
    direction: int = 1  # +1 = larger value -> larger expected return

    @abstractmethod
    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Return a wide (date, code) frame of factor values.

        The base implementation should *not* standardise; the pipeline does
        that downstream so we can run multiple normalisation strategies
        against the same raw factor.
        """

    def __call__(self, ohlcv: pd.DataFrame) -> FactorOutput:
        values = self.compute(ohlcv)
        return FactorOutput(
            name=self.name,
            values=values,
            direction=self.direction,
            description=self.description,
        )

    # Convenience: most factors need ``close`` pivoted; expose a helper.
    @staticmethod
    def pivot(ohlcv: pd.DataFrame, value: str = "close") -> pd.DataFrame:
        return (
            ohlcv.pivot(index="trade_date", columns="ts_code", values=value)
            .sort_index()
            .astype(float)
        )
