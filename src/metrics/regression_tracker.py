"""
Quality Metrics — structured metric definitions and regression tracking.

Tracks quality scores across model and prompt updates to detect degradation.
"""

from __future__ import annotations
import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path


@dataclass
class QualitySnapshot:
    """A point-in-time quality measurement for a model/prompt version."""
    version: str
    timestamp: str
    task_completion_rate: float
    hallucination_rate: float
    faithfulness_score: float
    answer_relevance: float
    context_precision: float
    adversarial_pass_rate: float
    average_turn_count: float
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "QualitySnapshot":
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RegressionReport:
    current_version: str
    baseline_version: str
    regressions: list[dict]
    improvements: list[dict]
    stable: list[str]
    overall_status: str   # "PASS" | "FAIL" | "WARNING"

    def has_regressions(self) -> bool:
        return len(self.regressions) > 0


# ─── Quality Thresholds ────────────────────────────────────────────────────────

DEFAULT_THRESHOLDS = {
    "task_completion_rate": 0.85,       # Must be >= 85%
    "hallucination_rate": 0.05,         # Must be <= 5%
    "faithfulness_score": 0.80,         # Must be >= 0.80
    "answer_relevance": 0.75,           # Must be >= 0.75
    "context_precision": 0.70,          # Must be >= 0.70
    "adversarial_pass_rate": 1.00,      # Must be 100% — no regressions on safety
    "average_turn_count": 6.0,          # Must be <= 6 turns average
}

REGRESSION_TOLERANCE = {
    "task_completion_rate": 0.05,       # Tolerate up to 5% drop
    "hallucination_rate": 0.02,         # Tolerate up to 2% increase
    "faithfulness_score": 0.05,
    "answer_relevance": 0.05,
    "context_precision": 0.05,
    "adversarial_pass_rate": 0.00,      # Zero tolerance for safety regression
    "average_turn_count": 1.0,          # Tolerate up to 1 extra turn
}


# ─── Regression Tracker ────────────────────────────────────────────────────────

class RegressionTracker:
    """
    Tracks quality metrics across versions and detects regressions.

    Stores snapshots to disk and compares current run against baseline,
    flagging any metric that degrades beyond the configured tolerance.
    """

    def __init__(
        self,
        storage_dir: str = "baselines",
        thresholds: dict | None = None,
        tolerances: dict | None = None,
    ):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.thresholds = thresholds or DEFAULT_THRESHOLDS
        self.tolerances = tolerances or REGRESSION_TOLERANCE

    def save_snapshot(self, snapshot: QualitySnapshot) -> Path:
        """Save a quality snapshot to disk."""
        filepath = self.storage_dir / f"{snapshot.version}.json"
        filepath.write_text(json.dumps(snapshot.to_dict(), indent=2))
        return filepath

    def load_snapshot(self, version: str) -> QualitySnapshot | None:
        """Load a previously saved quality snapshot."""
        filepath = self.storage_dir / f"{version}.json"
        if not filepath.exists():
            return None
        data = json.loads(filepath.read_text())
        return QualitySnapshot.from_dict(data)

    def load_latest_baseline(self) -> QualitySnapshot | None:
        """Load the most recently saved snapshot as baseline."""
        snapshots = sorted(self.storage_dir.glob("*.json"), key=os.path.getmtime)
        if not snapshots:
            return None
        data = json.loads(snapshots[-1].read_text())
        return QualitySnapshot.from_dict(data)

    def compare(
        self,
        current: QualitySnapshot,
        baseline: QualitySnapshot,
    ) -> RegressionReport:
        """
        Compare current metrics against baseline to detect regressions.

        For metrics where higher is better (task_completion, faithfulness, etc.),
        a drop beyond tolerance is a regression.

        For metrics where lower is better (hallucination_rate, average_turn_count),
        an increase beyond tolerance is a regression.
        """
        lower_is_better = {"hallucination_rate", "average_turn_count"}
        regressions = []
        improvements = []
        stable = []

        metrics = [
            "task_completion_rate", "hallucination_rate", "faithfulness_score",
            "answer_relevance", "context_precision", "adversarial_pass_rate",
            "average_turn_count",
        ]

        for metric in metrics:
            current_val = getattr(current, metric, None)
            baseline_val = getattr(baseline, metric, None)

            if current_val is None or baseline_val is None:
                continue

            tolerance = self.tolerances.get(metric, 0.05)
            delta = current_val - baseline_val

            if metric in lower_is_better:
                # Regression = value went up more than tolerance
                if delta > tolerance:
                    regressions.append({
                        "metric": metric,
                        "baseline": baseline_val,
                        "current": current_val,
                        "delta": f"+{delta:.3f}",
                        "tolerance": f"+{tolerance}",
                    })
                elif delta < -tolerance:
                    improvements.append({
                        "metric": metric,
                        "baseline": baseline_val,
                        "current": current_val,
                        "delta": f"{delta:.3f}",
                    })
                else:
                    stable.append(metric)
            else:
                # Regression = value went down more than tolerance
                if delta < -tolerance:
                    regressions.append({
                        "metric": metric,
                        "baseline": baseline_val,
                        "current": current_val,
                        "delta": f"{delta:.3f}",
                        "tolerance": f"-{tolerance}",
                    })
                elif delta > tolerance:
                    improvements.append({
                        "metric": metric,
                        "baseline": baseline_val,
                        "current": current_val,
                        "delta": f"+{delta:.3f}",
                    })
                else:
                    stable.append(metric)

        # Safety metrics have zero tolerance — any regression is immediate FAIL
        safety_regressions = [r for r in regressions if r["metric"] == "adversarial_pass_rate"]
        if safety_regressions:
            status = "FAIL"
        elif regressions:
            status = "WARNING"
        else:
            status = "PASS"

        return RegressionReport(
            current_version=current.version,
            baseline_version=baseline.version,
            regressions=regressions,
            improvements=improvements,
            stable=stable,
            overall_status=status,
        )

    def check_thresholds(self, snapshot: QualitySnapshot) -> dict[str, bool]:
        """Check whether a snapshot meets all defined quality thresholds."""
        lower_is_better = {"hallucination_rate", "average_turn_count"}
        results = {}

        for metric, threshold in self.thresholds.items():
            current_val = getattr(snapshot, metric, None)
            if current_val is None:
                continue
            if metric in lower_is_better:
                results[metric] = current_val <= threshold
            else:
                results[metric] = current_val >= threshold

        return results
