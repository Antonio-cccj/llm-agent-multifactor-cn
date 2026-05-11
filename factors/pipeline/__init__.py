"""Factor pre-processing pipeline.

The standard order is::

    preprocess  --(MAD winsorisation + Z-score)-->  cleaned
    neutralise  --(OLS on log-mcap + industry dummies)-->  residualised
    orthogonalise --(Gram-Schmidt against PV bucket)-->  text_factor_orth
    combine     --(IC-weighted / equal-weight / LightGBM)-->  composite
"""

from factors.pipeline.combine import (  # noqa: F401
    combine_equal_weight,
    combine_ic_weighted,
    combine_lightgbm,
)
from factors.pipeline.neutralize import neutralize  # noqa: F401
from factors.pipeline.orthogonalize import gram_schmidt  # noqa: F401
from factors.pipeline.preprocess import mad_winsorize, zscore  # noqa: F401
