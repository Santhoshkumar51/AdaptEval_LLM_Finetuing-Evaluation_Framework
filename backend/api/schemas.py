"""
Pydantic schemas for all AdaptEval API request and response payloads.
"""

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class SupportedModel(str, Enum):
    """Base language models supported by AdaptEval."""

    MISTRAL_7B = "mistralai/Mistral-7B-v0.1"
    LLAMA3_8B = "meta-llama/Meta-Llama-3-8B"
    QWEN2_7B = "Qwen/Qwen2-7B"


class ModelInfo(BaseModel):
    model_id: str = Field(..., description="Hugging Face model ID")
    display_name: str = Field(..., description="Human-readable name for UI dropdown")
    parameters: str = Field(..., description="Approximate parameter count")
    description: str = Field(..., description="One-line model description")


class ModelsResponse(BaseModel):
    models: List[ModelInfo]


class JobStatus(str, Enum):
    QUEUED = "queued"
    PREPARING = "preparing"
    TRAINING = "training"
    EVALUATING = "evaluating"
    COMPLETE = "complete"
    FAILED = "failed"


class FinetuneRequest(BaseModel):
    model_id: SupportedModel = Field(..., description="Selected base model ID")


class FinetuneJobResponse(BaseModel):
    job_id: str = Field(..., description="UUID for this fine-tuning run")
    status: JobStatus = Field(..., description="Initial job status")
    message: str = Field(..., description="Human-readable status message")


class TrainingProgress(BaseModel):
    current_epoch: int = Field(..., description="Current epoch")
    total_epochs: int = Field(..., description="Total epochs configured")
    train_loss: float = Field(..., description="Latest training loss")
    eval_loss: float = Field(..., description="Latest validation loss")
    elapsed_mins: float = Field(..., description="Elapsed time in minutes")


class StatusResponse(BaseModel):
    job_id: str = Field(..., description="Job UUID")
    status: JobStatus = Field(..., description="Current lifecycle state")
    progress: Optional[TrainingProgress] = Field(None, description="Training progress")
    error: Optional[str] = Field(None, description="Error message if failed")


class ModelMetrics(BaseModel):
    rouge_l: float = Field(0.0, description="ROUGE-L F1 score on held-out test set")
    perplexity: float = Field(0.0, description="Mean perplexity on held-out test set")

    # New — all optional so old payloads still validate.
    rouge_1: Optional[float] = Field(None, description="ROUGE-1 F1")
    rouge_2: Optional[float] = Field(None, description="ROUGE-2 F1")
    bertscore_f1: Optional[float] = Field(None, description="BERTScore F1 (null if unavailable)")
    avg_latency_s: Optional[float] = Field(None, description="Average generation latency per sample (s)")


class ImprovementMetrics(BaseModel):
    rouge_l_delta: float = Field(0.0, description="ROUGE-L change (fine-tuned - baseline)")
    perplexity_delta: float = Field(0.0, description="Perplexity reduction (baseline - fine-tuned)")

    rouge_1_delta: Optional[float] = Field(None, description="ROUGE-1 change")
    rouge_2_delta: Optional[float] = Field(None, description="ROUGE-2 change")
    bertscore_delta: Optional[float] = Field(None, description="BERTScore change")


class SamplePrediction(BaseModel):
    input: str = Field(..., description="Input prompt")
    baseline_output: str = Field(..., description="Baseline model response")
    finetuned_output: str = Field(..., description="Fine-tuned model response")
    reference: str = Field(..., description="Ground-truth reference")


class AdapterInfo(BaseModel):
    size_mb: float = Field(..., description="Adapter size in MB")
    trained_params_pct: float = Field(..., description="% of params trained")
    training_time_mins: float = Field(..., description="Training time in minutes")


class LossPoint(BaseModel):
    """One epoch's train and evaluation loss."""

    epoch: int = Field(..., description="Epoch number")
    train_loss: float = Field(..., description="Training loss at this epoch")
    eval_loss: float = Field(..., description="Validation loss at this epoch")


class StepLossPoint(BaseModel):
    """One optimizer step. eval_loss is only present at evaluation steps."""

    step: int
    epoch: Optional[float] = None
    train_loss: Optional[float] = None
    eval_loss: Optional[float] = None


class DatasetStats(BaseModel):
    """Row counts for each dataset split."""

    train: int = Field(..., description="Training examples")
    val: int = Field(..., description="Validation examples")
    test: int = Field(..., description="Test examples")
    total: int = Field(..., description="Total examples in uploaded file")


class WinStats(BaseModel):
    n: int = 0
    wins: int = 0
    losses: int = 0
    ties: int = 0
    win_rate: float = 0.0
    loss_rate: float = 0.0
    tie_rate: float = 0.0


class HistogramBin(BaseModel):
    label: str
    bin_start: float
    bin_end: float
    baseline: int = 0
    finetuned: int = 0


class ConfidenceInterval(BaseModel):
    mean_delta: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 0.0
    significant: bool = False
    n: int = 0


class ExampleItem(BaseModel):
    index: int
    input: str = ""
    reference: str = ""
    baseline_output: str = ""
    finetuned_output: str = ""
    baseline_score: float = 0.0
    finetuned_score: float = 0.0
    delta: float = 0.0


class ExamplesBlock(BaseModel):
    best: List[ExampleItem] = Field(default_factory=list)
    worst: List[ExampleItem] = Field(default_factory=list)


class ResultsResponse(BaseModel):
    """Full evaluation results returned to the dashboard."""

    job_id: str = Field(..., description="Job UUID")
    model_id: str = Field(..., description="Base model used")
    baseline: ModelMetrics = Field(..., description="Baseline metrics")
    finetuned: ModelMetrics = Field(..., description="Fine-tuned metrics")
    improvement: ImprovementMetrics = Field(..., description="Delta metrics")
    samples: List[SamplePrediction] = Field(..., description="Sample comparisons")
    adapter: AdapterInfo = Field(..., description="Adapter metadata")

    loss_history: List[LossPoint] = Field(
        default_factory=list,
        description="Per-epoch loss curve data",
    )

    dataset_stats: DatasetStats = Field(
        default=DatasetStats(train=0, val=0, test=0, total=0),
        description="Dataset split sizes",
    )

    # ── New fields (all defaulted so old responses still validate) ──
    step_history: List[StepLossPoint] = Field(default_factory=list)
    win_stats: Optional[WinStats] = None
    score_histogram: List[HistogramBin] = Field(default_factory=list)
    confidence_intervals: Dict[str, ConfidenceInterval] = Field(default_factory=dict)
    examples: Optional[ExamplesBlock] = None


# ── Playground ────────────────────────────────────────────────────────────────

class PlaygroundRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    max_new_tokens: int = Field(128, ge=16, le=256)


class PlaygroundResponse(BaseModel):
    prompt: str
    baseline_output: str
    finetuned_output: str
    baseline_latency_s: float
    finetuned_latency_s: float