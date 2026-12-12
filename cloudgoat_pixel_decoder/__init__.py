"""CloudGoat Pixel Decoder (CPD).

A standalone, trunk-agnostic decoder for fixed-length K-byte
(default K=3, an RGB pixel) autoregressive models. Plug it into any
trunk that emits one hidden state per patch -- Transformer, RNN, or
anything else.
"""

from .decoder import CloudGoatPixelDecoder
from .utf8_mask import (
    GROUND,
    allowed_bytes,
    analyze,
    classify_error,
    confirmed_len,
    fold_state,
    transition,
)

__version__ = "0.1.0"

__all__ = [
    "CloudGoatPixelDecoder",
    "GROUND",
    "allowed_bytes",
    "analyze",
    "classify_error",
    "confirmed_len",
    "fold_state",
    "transition",
    "__version__",
]
