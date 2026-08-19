"""Read-only FastAPI contracts for deterministic student mastery state."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Request, status

from app.mastery import (
    STUDENT_ID_PATTERN,
    MasteryPersistenceError,
    MasteryRepository,
    StudentMastery,
)


router = APIRouter(prefix="/students", tags=["student-mastery"])
LOGGER = logging.getLogger(__name__)


def _store(request: Request) -> MasteryRepository:
    store = getattr(request.app.state, "mastery_store", None)
    if not isinstance(store, MasteryRepository):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "mastery_unavailable",
                "message": "Student mastery is unavailable.",
            },
        )
    return store


@router.get(
    "/{student_id}/mastery",
    response_model=StudentMastery,
    summary="Read deterministic concept mastery evidence for one student",
)
async def get_student_mastery(
    student_id: Annotated[
        str,
        Path(
            min_length=1,
            max_length=64,
            pattern=STUDENT_ID_PATTERN.pattern,
        ),
    ],
    request: Request,
) -> StudentMastery:
    """Return safe projections only; raw assessment events remain internal."""

    try:
        return await asyncio.to_thread(
            _store(request).get_student_mastery,
            student_id,
        )
    except MasteryPersistenceError as error:
        LOGGER.error(
            "Mastery read failed safely (%s).",
            type(error).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "mastery_unavailable",
                "message": "Student mastery is unavailable.",
            },
        ) from None
