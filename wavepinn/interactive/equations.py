from typing import Tuple

import numpy as np

from wavepinn.experiments.evaluation import Result
from wavepinn.experiments.metrics import reference_coefficients


def fitted_equations(result: Result, symbols: Tuple[str, ...]) -> str:
    def equation(coefficients: np.ndarray, mask: np.ndarray) -> str:
        terms = " ".join(
            f"{value:+.3f} {symbol}"
            for value, symbol, active in zip(coefficients, symbols, mask, strict=True)
            if active
        )
        return (terms.lstrip("+") or "0") + " = F"

    truth = reference_coefficients(result.system)
    true_equation = equation(truth, truth != 0)
    learned = equation(np.asarray(result.fit.coefficients), result.mask)
    return (
        rf"\[\text{{True}}\quad {true_equation}\]"
        rf"\[\text{{Learned}}\quad {learned}\]"
        f"<center>Relative forecast error <b>{result.scores.relative_future:.1%}</b></center>"
    )
