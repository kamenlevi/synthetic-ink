"""painted_ink: real ink laid anew on real bare papyrus, with an exact answer key.

A calculated film (`film`) is the weaker second choice, for scans without marked ink."""
from .ink import paint as film
from .library import load as load_library
from .newshape import paint
from .realink import Donor, Laid, move, paint_moved
from .strokes import lay_strokes, one_stroke

__all__ = ["paint", "paint_moved", "move", "Donor", "Laid", "load_library", "film", "lay_strokes", "one_stroke"]
