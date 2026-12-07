"""Opening names (Lichess chess-openings data set, CC0) and book detection."""
from .book import OpeningBook, OpeningInfo, default_book  # noqa: F401

__all__ = ["OpeningBook", "OpeningInfo", "default_book"]
