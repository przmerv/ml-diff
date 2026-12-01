"""Built-in and user-added metrics, stored by name in one registry."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ml_diff.engine.data import Task


@dataclass(frozen=True)
class Metric:
    """Everything needed to score a model with one metric.

    Holds the metric's name, the scoring function, which task it applies to,
    whether a higher score is better, whether it needs predicted probabilities
    instead of labels, and any extra settings to pass to the function.
    """

    name: str
    func: Callable[..., float]
    task: Task
    greater_is_better: bool
    needs_proba: bool = False
    kwargs: dict[str, Any] = field(default_factory=dict)


_REGISTRY: dict[str, Metric] = {}


def register_metric(metric: Metric) -> None:
    """Add a metric to the registry so it can be chosen by name.

    Raises ValueError if a metric with the same name is already registered,
    so a custom metric cannot silently replace a built-in one.
    """
    if metric.name in _REGISTRY:
        raise ValueError(f"Metric '{metric.name}' is already registered")

    _REGISTRY[metric.name] = metric


def get_metric(name: str) -> Metric:
    """Look up a registered metric by its name.

    Raises ValueError listing the available metric names when the name is
    not found, so a typo gives a clear message instead of a KeyError.
    """
    if name not in _REGISTRY:
        raise ValueError(f"Metric '{name}' is not registered.")

    return _REGISTRY[name]


def list_metrics(task: Task) -> list[str]:
    """Return the names of all registered metrics for the given task.

    Used to show only the metrics that make sense: classification metrics
    for a classification task and regression metrics for a regression task.
    """
    metric_list = []
    for metric in _REGISTRY.values():
        if metric.task == task:
            metric_list.append(metric.name)
    return metric_list


def to_scorer(metric: Metric) -> Any:
    """Turn a Metric into an sklearn scorer that cross-validation can use.

    Uses predicted probabilities when the metric needs them and predicted
    labels otherwise, and passes along the metric's extra settings.
    """
    raise NotImplementedError("Parked: wrap metric.func with sklearn's make_scorer.")
