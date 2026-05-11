"""Factor library.

Submodules
----------
- :mod:`factors.base`         - ``Factor`` ABC.
- :mod:`factors.price_volume` - 22 cross-section price/volume factors.
- :mod:`factors.fundamental`  - quality/value/growth factors (minimal stubs).
- :mod:`factors.text_llm`     - LLM-driven research-report factors.
- :mod:`factors.pipeline`     - preprocess / neutralise / orthogonalise / combine.
"""

from factors.base import Factor, FactorOutput  # noqa: F401
from factors.price_volume import PRICE_VOLUME_FACTORS  # noqa: F401
