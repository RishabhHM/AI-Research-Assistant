from fastapi import APIRouter, HTTPException, Path, Query
from src.dependencies import SessionDep
from src.repositories.paper import PaperRepository
from src.schemas.paper import PaperResponse

router = APIRouter(prefix="/papers", tags=["Papers"])


@router.get("", response_model=list[PaperResponse])
def list_papers(
    session: SessionDep,
    limit: int = Query(100, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    return PaperRepository(session).get_all(limit=limit, offset=offset)


@router.get("/{arxiv_id}", response_model=PaperResponse)
def get_paper(
    session: SessionDep,
    arxiv_id: str = Path(pattern=r"^\d{4}\.\d{4,5}(v\d+)?$", description="e.g. '2401.00001' or '2401.00001v1'"),
):
    paper = PaperRepository(session).get_by_arxiv_id(arxiv_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    return paper
