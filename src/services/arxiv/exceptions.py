class ArxivError(Exception):
    """Base for all arXiv failures."""


class ArxivAPIError(ArxivError):
    """A request failed: network error, rejected request, or retries exhausted."""


class ArxivParseError(ArxivError):
    """The response is not a usable arXiv feed."""


class PdfTooLargeError(ArxivAPIError):
    """The PDF exceeds the configured size limit; retrying won't help."""
