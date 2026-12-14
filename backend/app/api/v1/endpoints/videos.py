from typing import List, Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from app.services.scrimba_service import create_explainer, get_explainer
from app.services.youtube_service import search_videos

router = APIRouter()


class VideoItem(BaseModel):
    video_id: str
    title: str
    channel: str = ""
    thumbnail: str = ""
    duration: str = ""
    published: str = ""
    url: str
    embed_url: str


class VideoSearchResponse(BaseModel):
    mode: str  # "youtube" (real results) or "link" (no key / YouTube unavailable)
    query: str
    videos: List[VideoItem] = []
    search_url: str
    message: str = ""


class ScrimbaExplainRequest(BaseModel):
    topic_id: Optional[str] = None
    topic_title: str = Field(..., min_length=2, max_length=150)
    prompt: Optional[str] = Field(default=None, max_length=1000)
    level: str = "Beginner"
    mode: str = "landscape"


class ScrimbaExplainResponse(BaseModel):
    mode: str  # "scrimba", "unconfigured", or "error"
    id: Optional[str] = None
    status: str  # "generating", "ready", "failed", or "unconfigured"
    title: str = ""
    url: Optional[str] = None
    embed_url: Optional[str] = None
    duration_ms: Optional[int] = None
    error: Optional[str] = None
    message: str = ""


@router.get("/search", response_model=VideoSearchResponse)
def search(q: str = Query(..., min_length=2, max_length=100), max_results: int = Query(4, ge=1, le=8)):
    """Find YouTube video explanations for any concept."""
    return VideoSearchResponse(**search_videos(q, max_results))


@router.post("/explain", response_model=ScrimbaExplainResponse)
def start_scrimba_explainer(req: ScrimbaExplainRequest):
    """Generate (or return cached) AI-narrated video explanation via Scrimba Explain API."""
    return ScrimbaExplainResponse(
        **create_explainer(
            topic_title=req.topic_title,
            prompt=req.prompt,
            level=req.level,
            topic_id=req.topic_id,
            mode=req.mode,
        )
    )


@router.get("/explain/{explainer_id}", response_model=ScrimbaExplainResponse)
def check_scrimba_explainer(explainer_id: str):
    """Poll Scrimba Explain API status for a generated video explanation."""
    return ScrimbaExplainResponse(**get_explainer(explainer_id))
