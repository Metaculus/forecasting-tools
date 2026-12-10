import json
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest

from forecasting_tools import ApiFilter, BinaryQuestion, MetaculusClient

MODULE = "forecasting_tools.helpers.metaculus_client"


@pytest.fixture(autouse=True)
def no_sleep() -> Iterator[None]:
    with patch.object(MetaculusClient, "_sleep_between_requests"):
        yield


def _client() -> MetaculusClient:
    return MetaculusClient(base_url="http://x", token="t")


def _question(text: str, num_active_forecasters: int | None) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=text, num_active_forecasters=num_active_forecasters
    )


def test_active_forecasters_filter_keeps_only_questions_meeting_threshold() -> None:
    client = _client()
    api_filter = ApiFilter(num_active_forecasters_gte=3)
    questions = [_question("many", 5), _question("few", 2), _question("hidden", None)]

    filtered = client._apply_local_filters(questions, api_filter)

    assert [question.question_text for question in filtered] == ["many"]


def test_active_forecasters_filter_includes_questions_at_threshold() -> None:
    client = _client()
    api_filter = ApiFilter(num_active_forecasters_gte=3)
    questions = [_question("exact", 3), _question("below", 2)]

    filtered = client._apply_local_filters(questions, api_filter)

    assert [question.question_text for question in filtered] == ["exact"]


def test_active_forecasters_filter_does_not_exclude_when_unset() -> None:
    client = _client()
    api_filter = ApiFilter()
    questions = [_question("many", 5), _question("hidden", None)]

    filtered = client._apply_local_filters(questions, api_filter)

    assert len(filtered) == 2


def test_active_forecasters_filter_is_not_sent_as_url_param() -> None:
    client = _client()
    api_filter = ApiFilter(num_active_forecasters_gte=3)

    url_params = client._create_url_params_for_search(api_filter)

    assert not any("forecaster" in key for key in url_params)


def _question_json(question_id: int, forecaster_count: int | None) -> dict:
    latest = (
        None if forecaster_count is None else {"forecaster_count": forecaster_count}
    )
    return {
        "id": question_id,
        "title": f"Question {question_id}",
        "type": "binary",
        "status": "open",
        "aggregations": {"recency_weighted": {"latest": latest}},
    }


def _api_page(posts: list[dict]) -> MagicMock:
    return MagicMock(status_code=200, content=json.dumps({"results": posts}).encode())


def test_unpacked_group_subquestions_are_filtered_individually() -> None:
    client = _client()
    group_post = {
        "id": 1,
        "group_of_questions": {
            "fine_print": "",
            "description": "",
            "resolution_criteria": "",
            "questions": [
                _question_json(11, 9),
                _question_json(12, 2),
                _question_json(13, None),
            ],
        },
    }
    api_filter = ApiFilter(
        num_active_forecasters_gte=5, group_question_mode="unpack_subquestions"
    )

    unpacked = client._post_json_to_questions_while_handling_groups(
        group_post, "unpack_subquestions"
    )
    filtered = client._apply_local_filters(unpacked, api_filter)

    assert [question.id_of_question for question in filtered] == [11]


async def test_get_questions_matching_filter_drops_low_active_forecaster_questions() -> (
    None
):
    pages = [
        _api_page(
            [
                {"id": 1, "question": _question_json(101, 2)},
                {"id": 2, "question": _question_json(102, None)},
            ]
        ),
        _api_page(
            [
                {"id": 3, "question": _question_json(103, 7)},
                {"id": 4, "question": _question_json(104, 1)},
            ]
        ),
        _api_page([{"id": 5, "question": _question_json(105, 5)}]),
        _api_page([]),
    ]
    api_filter = ApiFilter(num_active_forecasters_gte=5)

    with patch(f"{MODULE}.requests.get", side_effect=pages):
        questions = await _client().get_questions_matching_filter(
            api_filter, num_questions=2
        )

    assert [question.id_of_question for question in questions] == [103, 105]
