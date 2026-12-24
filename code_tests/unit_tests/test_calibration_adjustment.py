import numpy as np
import pandas as pd
import pytest

from forecasting_tools.calibration_adjustment import (
    ConstantShiftAdjuster,
    LogisticRecalibrationAdjuster,
)
from forecasting_tools.calibration_adjustment._training_data import (
    extract_bernoulli_observations,
)


def test_extract_skips_mc_rows_with_resolution_not_in_options() -> None:
    forecasts = pd.DataFrame(
        [
            {
                "type": "multiple_choice",
                "probability_yes_per_category": "[0.5, 0.5]",
                "options": '["A", "B"]',
                "resolution": "A",
            },
            {
                "type": "multiple_choice",
                "probability_yes_per_category": "[0.5, 0.5]",
                "options": '["A", "B"]',
                "resolution": "annulled",
            },
            {
                "type": "multiple_choice",
                "probability_yes_per_category": "[0.2, 0.8]",
                "options": '["A", "B"]',
                "resolution": "ambiguous",
            },
        ]
    )

    predictions, outcomes = extract_bernoulli_observations(forecasts)

    assert np.allclose(predictions, [0.5, 0.5])
    assert np.allclose(outcomes, [1.0, 0.0])

    adjuster = ConstantShiftAdjuster()
    adjuster.train(forecasts)
    assert adjuster.shift == pytest.approx(0.0)


def test_extract_raises_when_only_canceled_mc_rows_present() -> None:
    forecasts = pd.DataFrame(
        [
            {
                "type": "multiple_choice",
                "probability_yes_per_category": "[0.4, 0.6]",
                "options": '["A", "B"]',
                "resolution": "annulled",
            }
        ]
    )

    with pytest.raises(ValueError):
        extract_bernoulli_observations(forecasts)


def test_extract_skips_mc_row_when_any_probability_is_invalid() -> None:
    forecasts = pd.DataFrame(
        [
            {
                "type": "multiple_choice",
                "probability_yes_per_category": "[0.5, 0.5]",
                "options": '["A", "B"]',
                "resolution": "A",
            },
            {
                "type": "multiple_choice",
                "probability_yes_per_category": "[1.5, 0.5]",
                "options": '["A", "B"]',
                "resolution": "A",
            },
        ]
    )

    predictions, outcomes = extract_bernoulli_observations(forecasts)

    assert np.allclose(predictions, [0.5, 0.5])
    assert np.allclose(outcomes, [1.0, 0.0])


def test_mc_rows_accept_list_values_in_train_and_test() -> None:
    forecasts = pd.DataFrame(
        [
            {
                "type": "multiple_choice",
                "probability_yes_per_category": [0.7, 0.3],
                "options": ["A", "B"],
                "resolution": "A",
            },
            {
                "type": "multiple_choice",
                "probability_yes_per_category": [0.2, 0.8],
                "options": ["A", "B"],
                "resolution": "B",
            },
        ]
    )

    predictions, outcomes = extract_bernoulli_observations(forecasts)

    assert np.allclose(predictions, [0.7, 0.3, 0.2, 0.8])
    assert np.allclose(outcomes, [1.0, 0.0, 0.0, 1.0])

    adjuster = ConstantShiftAdjuster()
    adjuster.train(forecasts)
    assert adjuster.shift == pytest.approx(0.0)
    assert adjuster.test(forecasts) == pytest.approx((0.09 + 0.04) / 2)


def test_logistic_recalibration_recovers_known_parameters() -> None:
    bias, confidence = 0.5, 1.5
    rng = np.random.default_rng(0)
    probabilities = rng.uniform(0.05, 0.95, 20_000)
    log_odds = np.log(probabilities / (1 - probabilities))
    true_probabilities = 1 / (1 + np.exp(-(log_odds - bias) / confidence))
    resolved_yes = rng.random(len(probabilities)) < true_probabilities
    forecasts = pd.DataFrame(
        {
            "type": "binary",
            "probability_yes": probabilities,
            "resolution": np.where(resolved_yes, "yes", "no"),
        }
    )

    adjuster = LogisticRecalibrationAdjuster()
    adjuster.train(forecasts)

    assert adjuster.bias == pytest.approx(bias, abs=0.1)
    assert adjuster.confidence == pytest.approx(confidence, abs=0.1)
