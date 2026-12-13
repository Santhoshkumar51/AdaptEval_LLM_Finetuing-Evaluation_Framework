"""
POST /api/results/{job_id}/generate

Answers one user prompt with the baseline and the fine-tuned model.
"""

import logging

from fastapi import APIRouter, HTTPException, status

from backend import playground
from backend import pipeline
from backend.api.schemas import (
    JobStatus,
    PlaygroundRequest,
    PlaygroundResponse,
)
from backend.store import JOB_STORE


logger = logging.getLogger(__name__)

router = APIRouter()

ACTIVE_STATES = {"preparing", "training", "evaluating"}


def _state_value(value) -> str:
    return str(getattr(value, "value", value))


# A plain `def` endpoint runs in FastAPI's threadpool, so the blocking
# GPU work does not freeze the event loop.
@router.post(
    "/{job_id}/generate",
    response_model=PlaygroundResponse,
    summary="Compare baseline and fine-tuned answers for a custom prompt",
)
def generate(job_id: str, request: PlaygroundRequest) -> PlaygroundResponse:

    job = JOB_STORE.get(job_id)

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )

    if job["status"] != JobStatus.COMPLETE:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job is not complete yet (status: {job['status']}).",
        )

    prompt = request.prompt.strip()

    if not prompt:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Prompt must not be empty.",
        )

    # ── Test mode: stub answers so the UI can be built without a GPU ──
    if pipeline.TEST_MODE:
        return PlaygroundResponse(
            prompt=prompt,
            baseline_output=(
                "[TEST MODE] Generic baseline answer. Real output appears "
                "when TEST_MODE is False and a real run has finished."
            ),
            finetuned_output=(
                "[TEST MODE] Focused fine-tuned answer. Real output appears "
                "when TEST_MODE is False and a real run has finished."
            ),
            baseline_latency_s=1.8,
            finetuned_latency_s=1.9,
        )

    # Don't load a second 7B model while another job is using the GPU.
    if any(
        _state_value(other.get("status")) in ACTIVE_STATES
        for other in JOB_STORE.values()
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The GPU is busy with a running job. Try again when it finishes.",
        )

    try:
        result = playground.generate_comparison(
            job_id=job_id,
            model_id=job["model_id"],
            prompt=prompt,
            max_new_tokens=request.max_new_tokens,
        )

    except playground.PlaygroundBusy as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )

    except Exception as exc:
        logger.exception("Playground generation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Generation failed: {exc}",
        )

    return PlaygroundResponse(**result)