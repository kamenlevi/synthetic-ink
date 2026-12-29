"""ink-painter: calculated ink on real bare papyrus, every stroke new, with an answer key."""
from .kinds import Kinds
from .painter import Painted, Painter

__all__ = ["Kinds", "Painter", "Painted"]
__version__ = "1.0.0"
