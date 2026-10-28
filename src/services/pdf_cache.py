import os
import tempfile
from pathlib import Path


class PdfCache:
    """PDFs on disk, one file per arXiv paper *version*. Writes are atomic."""

    def __init__(self, cache_dir: Path):
        self._dir = cache_dir

    def path_for(self, pdf_url: str) -> Path:
        # ".../pdf/1810.04805v2" -> "1810.04805v2.pdf"; ".../pdf/cs/0112017v1" -> "cs_0112017v1.pdf"
        name = pdf_url.rstrip("/").split("/pdf/", 1)[-1].replace("/", "_")
        return self._dir / f"{name}.pdf"

    def get(self, pdf_url: str) -> Path | None:
        path = self.path_for(pdf_url)
        return path if path.exists() else None

    def put(self, pdf_url: str, content: bytes) -> Path:
        path = self.path_for(pdf_url)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file in the same folder, then rename: readers never see a half-written PDF.
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(content)
                os.fchmod(f.fileno(), 0o644)  # mkstemp creates 0600; cached PDFs should be readable like normal files
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return path
