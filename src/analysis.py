"""
Statistical analysis of per-sample evaluation scores.

Pure numpy, no GPU or ML libraries needed. Every function takes plain lists
of per-sample scores (baseline vs fine-tuned, same test samples, same order).
"""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np


TIE_EPSILON = 1e-4
HISTOGRAM_BINS = 10
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 42
EXAMPLE_TEXT_LIMIT = 1200


# ── Headline metrics (shared by real pipeline and test pipeline) ──────────────

def _opt_delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return round(b - a, 4)


def summarise_metrics(
    baseline_result: Dict[str, Any],
    finetuned_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Build the baseline / finetuned / improvement blocks."""

    def side(result: Dict[str, Any]) -> Dict[str, Any]:
        per_sample = result.get("per_sample") or {}
        bert = per_sample.get("bertscore_f1")

        return {
            "rouge_l": result["rouge_l"],
            "perplexity": result["perplexity"],
            "rouge_1": result.get("rouge_1"),
            "rouge_2": result.get("rouge_2"),
            "bertscore_f1": (
                round(float(np.mean(bert)), 4)
                if bert is not None and len(bert) > 0
                else None
            ),
            "avg_latency_s": result.get("avg_latency_s"),
        }

    base, tuned = side(baseline_result), side(finetuned_result)

    return {
        "baseline": base,
        "finetuned": tuned,
        "improvement": {
            "rouge_l_delta": round(tuned["rouge_l"] - base["rouge_l"], 4),
            "perplexity_delta": round(
                base["perplexity"] - tuned["perplexity"], 4
            ),
            "rouge_1_delta": _opt_delta(base["rouge_1"], tuned["rouge_1"]),
            "rouge_2_delta": _opt_delta(base["rouge_2"], tuned["rouge_2"]),
            "bertscore_delta": _opt_delta(
                base["bertscore_f1"], tuned["bertscore_f1"]
            ),
        },
    }


# ── Win rate ──────────────────────────────────────────────────────────────────

def win_stats(
    baseline: Sequence[float],
    finetuned: Sequence[float],
    tie_epsilon: float = TIE_EPSILON,
) -> Dict[str, Any]:
    """Count samples where fine-tuned wins, loses, or ties (|diff| <= eps)."""

    base = np.asarray(baseline, dtype=float)
    tuned = np.asarray(finetuned, dtype=float)
    n = int(len(base))

    if n == 0:
        return {
            "n": 0, "wins": 0, "losses": 0, "ties": 0,
            "win_rate": 0.0, "loss_rate": 0.0, "tie_rate": 0.0,
        }

    diff = tuned - base
    wins = int(np.sum(diff > tie_epsilon))
    losses = int(np.sum(diff < -tie_epsilon))
    ties = n - wins - losses

    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": round(wins / n, 4),
        "loss_rate": round(losses / n, 4),
        "tie_rate": round(ties / n, 4),
    }


# ── Histogram ─────────────────────────────────────────────────────────────────

def score_histogram(
    baseline: Sequence[float],
    finetuned: Sequence[float],
    bins: int = HISTOGRAM_BINS,
    low: float = 0.0,
    high: float = 1.0,
) -> List[Dict[str, Any]]:
    """Shared-bin histogram of per-sample scores for both models."""

    edges = np.linspace(low, high, bins + 1)
    base_counts, _ = np.histogram(np.clip(baseline, low, high), bins=edges)
    tuned_counts, _ = np.histogram(np.clip(finetuned, low, high), bins=edges)

    return [
        {
            "bin_start": round(float(edges[i]), 4),
            "bin_end": round(float(edges[i + 1]), 4),
            "label": f"{edges[i]:.1f}-{edges[i + 1]:.1f}",
            "baseline": int(base_counts[i]),
            "finetuned": int(tuned_counts[i]),
        }
        for i in range(bins)
    ]


# ── Paired bootstrap confidence interval ──────────────────────────────────────

def paired_bootstrap_ci(
    baseline: Sequence[float],
    finetuned: Sequence[float],
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    """
    Paired bootstrap 95% CI for the mean improvement.

    improvement = finetuned - baseline   (higher_is_better=True)
    improvement = baseline - finetuned   (higher_is_better=False, perplexity)

    Samples are resampled in pairs, so per-sample difficulty cancels out.
    """

    base = np.asarray(baseline, dtype=float)
    tuned = np.asarray(finetuned, dtype=float)
    n = len(base)

    if n == 0:
        return {
            "mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0,
            "significant": False, "n": 0,
        }

    diff = (tuned - base) if higher_is_better else (base - tuned)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)

    low, high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "mean_delta": round(float(diff.mean()), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "significant": bool(low > 0 or high < 0),
        "n": int(n),
    }


def paired_bootstrap_corpus_perplexity_ci(
    baseline_nll: Sequence[float],
    baseline_tokens: Sequence[int],
    finetuned_nll: Sequence[float],
    finetuned_tokens: Sequence[int],
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """
    Paired bootstrap 95% CI for the reduction in CORPUS perplexity
    (baseline - fine-tuned), where corpus perplexity is

        exp(total response NLL / total response tokens)

    This is the same quantity as the headline perplexity, so the interval
    brackets the headline difference. Examples are resampled in pairs.
    """

    b_nll = np.asarray(baseline_nll, dtype=float)
    b_tok = np.asarray(baseline_tokens, dtype=float)
    f_nll = np.asarray(finetuned_nll, dtype=float)
    f_tok = np.asarray(finetuned_tokens, dtype=float)

    n = len(b_nll)

    if n == 0 or n != len(f_nll):
        return {
            "mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0,
            "significant": False, "n": 0,
        }

    observed = float(
        np.exp(b_nll.sum() / b_tok.sum())
        - np.exp(f_nll.sum() / f_tok.sum())
    )

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    base_boot = np.exp(b_nll[idx].sum(axis=1) / b_tok[idx].sum(axis=1))
    tuned_boot = np.exp(f_nll[idx].sum(axis=1) / f_tok[idx].sum(axis=1))

    low, high = np.percentile(base_boot - tuned_boot, [2.5, 97.5])

    return {
        "mean_delta": round(observed, 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "significant": bool(low > 0 or high < 0),
        "n": int(n),
    }


# ── Best / worst examples ─────────────────────────────────────────────────────

def _clip(text: Optional[str], limit: int = EXAMPLE_TEXT_LIMIT) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit].rstrip() + " …"


def best_worst_examples(
    prompts: Sequence[str],
    references: Sequence[str],
    baseline_outputs: Sequence[str],
    finetuned_outputs: Sequence[str],
    baseline_scores: Sequence[float],
    finetuned_scores: Sequence[float],
    k: int = 3,
) -> Dict[str, List[Dict[str, Any]]]:
    """Samples where fine-tuning helped most (best) and hurt most (worst)."""

    base = np.asarray(baseline_scores, dtype=float)
    tuned = np.asarray(finetuned_scores, dtype=float)
    deltas = tuned - base
    order = np.argsort(deltas)

    def build(i: int) -> Dict[str, Any]:
        return {
            "index": int(i),
            "input": _clip(prompts[i]),
            "reference": _clip(references[i]),
            "baseline_output": _clip(baseline_outputs[i]),
            "finetuned_output": _clip(finetuned_outputs[i]),
            "baseline_score": round(float(base[i]), 4),
            "finetuned_score": round(float(tuned[i]), 4),
            "delta": round(float(deltas[i]), 4),
        }

    k = min(k, len(order))

    best = [build(i) for i in order[::-1][:k] if deltas[i] > 0]
    worst = [build(i) for i in order[:k] if deltas[i] < 0]

    return {"best": best, "worst": worst}


# ── Everything together ───────────────────────────────────────────────────────

def build_analysis(
    baseline_result: Dict[str, Any],
    finetuned_result: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run every analysis on the per-sample outputs of the two evaluations.

    Both results are the dicts returned by evaluate_single_model().
    """

    b = baseline_result["per_sample"]
    f = finetuned_result["per_sample"]

    cis: Dict[str, Any] = {
        "rouge_1": paired_bootstrap_ci(b["rouge_1"], f["rouge_1"]),
        "rouge_2": paired_bootstrap_ci(b["rouge_2"], f["rouge_2"]),
        "rouge_l": paired_bootstrap_ci(b["rouge_l"], f["rouge_l"]),
        "perplexity": paired_bootstrap_ci(
            b["perplexity"], f["perplexity"], higher_is_better=False
        ),
    }

    # Perplexity: bootstrap the corpus value (the headline number) when the
    # per-example NLL sums are available.
    if b.get("response_nll") and f.get("response_nll"):
        cis["perplexity"] = paired_bootstrap_corpus_perplexity_ci(
            b["response_nll"], b["response_tokens"],
            f["response_nll"], f["response_tokens"],
        )

    bb, ff = b.get("bertscore_f1"), f.get("bertscore_f1")

    if bb is not None and ff is not None and len(bb) and len(ff):
        cis["bertscore_f1"] = paired_bootstrap_ci(bb, ff)

    return {
        "win_stats": win_stats(b["rouge_l"], f["rouge_l"]),
        "score_histogram": score_histogram(b["rouge_l"], f["rouge_l"]),
        "confidence_intervals": cis,
        "examples": best_worst_examples(
            baseline_result["prompts"],
            baseline_result["references"],
            baseline_result["predictions"],
            finetuned_result["predictions"],
            b["rouge_l"],
            f["rouge_l"],
        ),
    }