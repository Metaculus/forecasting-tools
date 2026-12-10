import copy
import json
import logging
import os

import pytest

from code_tests.utilities_for_tests.misc_utils import replace_tzinfo_in_string
from forecasting_tools.data_models.data_organizer import DataOrganizer
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    ConditionalQuestion,
    DateQuestion,
    DiscreteQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)

logger = logging.getLogger(__name__)


def test_metaculus_question_is_jsonable() -> None:
    temp_writing_path = "temp/temp_metaculus_question.json"
    read_report_path = "code_tests/unit_tests/test_data_models/forecasting_test_data/metaculus_questions.json"
    questions = DataOrganizer.load_questions_from_file_path(read_report_path)

    _assert_correct_number_of_questions(questions)

    DataOrganizer.save_questions_to_file_path(questions, temp_writing_path)
    questions_2 = DataOrganizer.load_questions_from_file_path(temp_writing_path)
    assert len(questions) == len(questions_2)
    for question, question_2 in zip(questions, questions_2):
        assert question.question_text == question_2.question_text
        assert question.id_of_post == question_2.id_of_post
        assert question.state == question_2.state

        _assert_tzinfo_is_not_none(question)
        _assert_tzinfo_is_not_none(question_2)

        logger.info(
            f"\nQuestion 1 string: {str(question)}\nQuestion 2 string: {str(question_2)}"
        )

        assert replace_tzinfo_in_string(str(question)) == replace_tzinfo_in_string(
            str(question_2)
        ), "The questions are not identical in all the necessary ways"

    _assert_correct_number_of_questions(questions_2)
    os.remove(temp_writing_path)


def _assert_tzinfo_is_not_none(question: MetaculusQuestion) -> None:
    assert question.date_accessed.tzinfo is not None
    if question.open_time is not None:
        assert question.open_time.tzinfo is not None
    if question.close_time is not None:
        assert question.close_time.tzinfo is not None
    if question.scheduled_resolution_time is not None:
        assert question.scheduled_resolution_time.tzinfo is not None


def _assert_correct_number_of_questions(questions: list[MetaculusQuestion]) -> None:
    for question_type in DataOrganizer.get_all_question_types():
        questions_of_type = [
            question for question in questions if type(question) == question_type
        ]
        if question_type == DateQuestion:
            assert (
                len(questions_of_type) == 2
            ), f"Expected 2 {question_type.__name__} questions, got {len(questions_of_type)}"
        else:
            assert (
                len(questions_of_type) > 0
            ), f"Expected > 0 {question_type.__name__} questions, got {len(questions_of_type)}"

        for question in questions_of_type:
            api_type_name = question_type.get_api_type_name()  # type: ignore
            assert question.get_question_type() == api_type_name
            assert question.question_type == api_type_name  # type: ignore

            if type(question) is NumericQuestion:
                assert question.cdf_size == 201
            elif type(question) is DiscreteQuestion:
                assert question.cdf_size is not None
                assert question.cdf_size < 201


def test_binary_previous_forecasts_parsed_when_community_prediction_hidden() -> None:
    post_json = {
        "id": 1,
        "question": {
            "id": 2,
            "title": "Will it happen?",
            "type": "binary",
            "status": "open",
            "aggregations": {"recency_weighted": {"latest": None, "history": None}},
            "my_forecasts": {
                "history": [
                    {
                        "start_time": 1760000000.0,
                        "end_time": None,
                        "forecast_values": [0.3, 0.7],
                    }
                ]
            },
        },
    }

    question = BinaryQuestion.from_metaculus_api_json(post_json)

    assert question.community_prediction_at_access_time is None
    assert question.previous_forecasts is not None
    assert len(question.previous_forecasts) == 1
    assert question.previous_forecasts[0].prediction_in_decimal == 0.7


def _post_json_with_aggregations(aggregations: dict | None) -> dict:
    question_json: dict = {
        "id": 2,
        "title": "Will it happen?",
        "type": "binary",
        "status": "open",
    }
    if aggregations is not None:
        question_json["aggregations"] = aggregations
    return {"id": 1, "question": question_json}


def test_num_active_forecasters_parsed_from_recency_weighted_latest() -> None:
    post_json = _post_json_with_aggregations(
        {"recency_weighted": {"latest": {"forecaster_count": 5, "centers": [0.4]}}}
    )

    question = MetaculusQuestion.from_metaculus_api_json(post_json)

    assert question.num_active_forecasters == 5


def test_num_active_forecasters_is_none_without_aggregations() -> None:
    post_json = _post_json_with_aggregations(None)

    question = MetaculusQuestion.from_metaculus_api_json(post_json)

    assert question.num_active_forecasters is None


def test_num_active_forecasters_is_none_when_latest_is_null() -> None:
    post_json = _post_json_with_aggregations(
        {"recency_weighted": {"latest": None, "history": None}}
    )

    question = MetaculusQuestion.from_metaculus_api_json(post_json)

    assert question.num_active_forecasters is None


def test_num_active_forecasters_is_none_when_forecaster_count_is_null() -> None:
    post_json = _post_json_with_aggregations(
        {"recency_weighted": {"latest": {"forecaster_count": None}}}
    )

    question = MetaculusQuestion.from_metaculus_api_json(post_json)

    assert question.num_active_forecasters is None


def test_num_active_forecasters_is_parsed_for_binary_questions() -> None:
    post_json = _post_json_with_aggregations(
        {"recency_weighted": {"latest": {"forecaster_count": 7, "centers": [0.4]}}}
    )

    question = BinaryQuestion.from_metaculus_api_json(post_json)

    assert question.num_active_forecasters == 7


QUESTIONS_FIXTURE_PATH = "code_tests/unit_tests/test_data_models/forecasting_test_data/metaculus_questions.json"


@pytest.mark.parametrize(
    "fixture_index, question_class, expected_count",
    [
        (7, BinaryQuestion, 25),
        (31, NumericQuestion, 18),
        (33, MultipleChoiceQuestion, 18),
        (37, DateQuestion, 5),
        (38, DiscreteQuestion, 5),
    ],
)
def test_num_active_forecasters_parsed_from_api_fixtures(
    fixture_index: int, question_class: type[MetaculusQuestion], expected_count: int
) -> None:
    with open(QUESTIONS_FIXTURE_PATH) as fixture_file:
        fixture_questions: list[dict] = json.load(fixture_file)
    post_json = copy.deepcopy(fixture_questions[fixture_index]["api_json"])

    question = DataOrganizer.get_question_from_post_json(post_json)

    assert type(question) is question_class
    assert question.num_active_forecasters == expected_count


def test_num_active_forecasters_survives_json_round_trip() -> None:
    question = BinaryQuestion(question_text="Will it happen?", num_active_forecasters=5)

    reloaded = BinaryQuestion.model_validate_json(question.model_dump_json())

    assert reloaded.num_active_forecasters == 5


def test_saved_question_without_num_active_forecasters_loads_as_none() -> None:
    question = BinaryQuestion(question_text="Will it happen?", num_active_forecasters=5)
    older_payload = question.model_dump()
    del older_payload["num_active_forecasters"]

    reloaded = BinaryQuestion.model_validate(older_payload)

    assert reloaded.num_active_forecasters is None


def _subquestion_json(question_id: int, forecaster_count: int) -> dict:
    return {
        "id": question_id,
        "title": f"Subquestion {question_id}",
        "type": "binary",
        "status": "open",
        "my_forecasts": {"history": []},
        "aggregations": {
            "recency_weighted": {"latest": {"forecaster_count": forecaster_count}}
        },
    }


def test_conditional_wrapper_has_no_num_active_forecasters() -> None:
    post_json = {
        "id": 1,
        "question": {
            "id": 10,
            "title": "Conditional",
            "status": "open",
            "type": "conditional",
            "condition": _subquestion_json(11, 8),
            "condition_child": _subquestion_json(12, 9),
            "question_yes": _subquestion_json(13, 6),
            "question_no": _subquestion_json(14, 4),
        },
    }

    question = DataOrganizer.get_question_from_post_json(post_json)

    assert isinstance(question, ConditionalQuestion)
    assert question.num_active_forecasters is None
    assert question.question_yes.num_active_forecasters == 6
    assert question.question_no.num_active_forecasters == 4
