class ArxivError(Exception):
    """Base for all arXiv failures."""


class ArxivParseError(ArxivError):
    """The response is not a usable arXiv feed."""
