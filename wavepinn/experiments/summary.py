from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Tuple

import numpy as np
from numpy.typing import NDArray

from wavepinn.data.systems import Family
from wavepinn.experiments.evaluation import Result
from wavepinn.experiments.metrics import Scores


@dataclass(frozen=True)
class Summary:
    family: Family
    noise: float
    recovery: float
    coefficients: float
    future: float
    false_positives: NDArray[np.float64]
    missed: NDArray[np.float64]


def summarize(results: Iterable[Result]) -> Iterator[Summary]:
    groups: defaultdict[Tuple[Family, float], List[Scores]] = defaultdict(list)
    for result in results:
        groups[result.system.family, result.noise].append(result.scores)
    for (family, noise), scores in groups.items():
        yield Summary(
            family,
            noise,
            float(np.mean([row.exact for row in scores])),
            float(np.mean([row.relative_coefficients for row in scores])),
            float(np.mean([row.relative_future for row in scores])),
            np.mean([row.false_positives for row in scores], axis=0),
            np.mean([row.missed for row in scores], axis=0),
        )
