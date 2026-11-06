import re

from fastapi import APIRouter, HTTPException, Path, Query
from src.dependencies import SessionDep, SettingsDep
from src.models.paper import PdfStatus
from src.repositories.paper import PaperRepository
from src.schemas.paper import PaperDetailResponse, PaperResponse, PaperStats

router = APIRouter(prefix="/papers", tags=["Papers"])


@router.get("", response_model=list[PaperResponse])
def list_papers(
    session: SessionDep,
    limit: int = Query(100, ge=1, le=100),
    offset: int = Query(0, ge=0),
    status: PdfStatus | None = Query(None, description="Only papers whose PDF is in this state"),
):
    return PaperRepository(session).get_all(limit=limit, offset=offset, pdf_status=status)


@router.get("/stats", response_model=PaperStats)  # must come before /{arxiv_id}, or "stats" is read as an ID
def paper_stats(session: SessionDep, settings: SettingsDep):
    return PaperStats(**PaperRepository(session).stats(settings.pdf.max_attempts))


@router.get("/{arxiv_id}", response_model=PaperDetailResponse)
def get_paper(
    session: SessionDep,
    # New-style IDs only: old-style ones (cs/0112017) stopped in 2007 and daily ingestion never fetches them.
    arxiv_id: str = Path(pattern=r"^\d{4}\.\d{4,5}(v\d+)?$", description="e.g. '2401.00001' or '2401.00001v1'"),
):
    paper = PaperRepository(session).get_by_arxiv_id(re.sub(r"v\d+$", "", arxiv_id), with_sections=True)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    # Build the response while the session is open, so loading the sections can't happen after it closes.
    return PaperDetailResponse.model_validate(paper)
