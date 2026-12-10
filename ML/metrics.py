from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

TARGET_ORDER = ["NORM", "MI", "STTC", "CD", "HYP"]


class ClassMetrics(TypedDict):
    name: str
    auroc: float
    f1_score: float
    support: float | None
    average_precision: float | None
    precision: float
    recall: float


class MetricsResult:
    def __init__(
        self,
        *,
        macro_auroc: float,
        macro_f1: float,
        micro_f1: float,
        macro_ap: float,
        class_metrics: list[ClassMetrics] | None = None,
    ):
        self.macro_auroc: float = macro_auroc
        self.macro_f1: float = macro_f1
        self.micro_f1: float = micro_f1
        self.macro_ap: float = macro_ap

        self.class_metrics: dict[str, ClassMetrics] = {}
        if class_metrics is not None:
            self.class_metrics = {metric.name: metric for metric in class_metrics}

    def __getitem__(self, key: str) -> ClassMetrics:
        return self.class_metrics[key]

    def __setitem__(self, key: str, value: ClassMetrics) -> None:
        self.class_metrics[key] = value

    def to_table(self, *, decimals: int = 4) -> str:
        """Render MetricsResult as an aligned text table."""
        headers = ["class", "auroc", "ap", "f1", "precision", "recall", "support"]
        rows = []
        for name in TARGET_ORDER:
            m = self.class_metrics[name]
            rows.append(
                [
                    m["name"],
                    f"{m['auroc']:.{decimals}f}",
                    f"{m['average_precision']:.{decimals}f}"
                    if m["average_precision"] is not None
                    else "-",
                    f"{m['f1_score']:.{decimals}f}",
                    f"{m['precision']:.{decimals}f}",
                    f"{m['recall']:.{decimals}f}",
                    f"{m['support']}" if m["support"] is not None else "-",
                ]
            )

        # Column widths = max of header and all cells
        widths = [
            max(len(headers[c]), *(len(r[c]) for r in rows))
            for c in range(len(headers))
        ]

        def fmt_row(cells):
            return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))

        sep = "-+-".join("-" * w for w in widths)
        lines = [fmt_row(headers), sep]
        lines += [fmt_row(r) for r in rows]

        # Summary block
        lines.append("")
        lines.append(f"macro AUROC : {self.macro_auroc:.{decimals}f}")
        lines.append(f"macro AP    : {self.macro_ap:.{decimals}f}")
        lines.append(f"macro F1    : {self.macro_f1:.{decimals}f}")
        lines.append(f"micro F1    : {self.micro_f1:.{decimals}f}")
        return "\n".join(lines)


def calculate_metrics(
    y_true: NDArray[np.int_],
    y_score: NDArray[np.floating],
    y_pred: NDArray[np.int_] | None = None,
    thresholds: float | list[float] = 0.5,
) -> MetricsResult:

    y_true = np.asarray(y_true, dtype=int)

    if y_pred is None:
        y_pred = (np.asarray(y_score) >= thresholds).astype(int)
    else:
        y_pred = np.asarray(y_pred, dtype=int)

    macro_auroc = float(roc_auc_score(y_true, y_score, average="macro"))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    macro_ap = float(average_precision_score(y_true, y_score, average="macro"))

    result = MetricsResult(
        macro_auroc=macro_auroc,
        macro_f1=macro_f1,
        micro_f1=micro_f1,
        macro_ap=macro_ap,
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=None,
        zero_division=0,
    )

    for i in range(5):
        metric = ClassMetrics(
            name=TARGET_ORDER[i],
            auroc=float(roc_auc_score(y_true[:, i], y_score[:, i])),
            f1_score=f1[i],
            support=support[i],
            average_precision=float(
                average_precision_score(y_true[:, i], y_score[:, i])
            ),
            precision=precision[i],
            recall=recall[i],
        )
        result[TARGET_ORDER[i]] = metric
    return result
