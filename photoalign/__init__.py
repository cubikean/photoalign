"""photoalign — superposition parfaite de photos avant/après."""

__version__ = "0.1.0"

from .align import AlignResult, estimate_transform  # noqa: E402,F401
from .crop import largest_valid_rect  # noqa: E402,F401
