import unittest
from dataclasses import replace

import numpy as np

from tests.interactive.examples import example_result
from wavepinn.interactive.equations import fitted_equations


class TestEquations(unittest.TestCase):
    def test_equations_include_only_active_terms_and_current_error(self) -> None:
        # given
        result = example_result()
        symbols = ("U", "V", "A", "X", "Y", "P", "Q")

        # when
        text = fitted_equations(result, symbols)

        # then
        self.assertIn(r"\[\text{True}\quad 1.000 A -2.250 X -2.250 Y = F\]", text)
        self.assertIn(r"\[\text{Learned}\quad 0.990 A -2.140 X -2.220 Y = F\]", text)
        self.assertIn("Relative forecast error", text)
        self.assertIn("6.2%", text)

    def test_empty_selection_prints_zero_residual_left_side(self) -> None:
        # given
        result = replace(example_result(), mask=np.zeros(7, bool))

        # when
        text = fitted_equations(result, tuple("ABCDEFG"))

        # then
        self.assertIn(r"\text{Learned}\quad 0 = F", text)

    def test_missing_operator_labels_cannot_silently_hide_a_term(self) -> None:
        # given
        result = example_result()

        # when & then
        with self.assertRaises(ValueError):
            fitted_equations(result, ("U", "V"))
