import asyncio
from unittest.mock import AsyncMock, Mock

import litellm
import pytest
from litellm.types.utils import Choices, Message, ModelResponse, Usage

from forecasting_tools.ai_models.general_llm import GeneralLlm
from run_bots import get_default_bot_dict, make_openrouter_provider_pin
from scripts import check_openrouter_provider_pins
from scripts.check_openrouter_provider_pins import (
    LIVE_PROBE_ATTEMPTS,
    ProviderPin,
    add_live_call_errors,
    check_pin,
    collect_provider_pins,
    describe_error,
    endpoints_matching_slug,
    main,
    probe_pinned_llm,
    summarize_broken_pins,
)

UP = 0
DOWN = -5


@pytest.fixture(autouse=True)
def no_pause_between_live_probe_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        check_openrouter_provider_pins, "SECONDS_BETWEEN_LIVE_PROBE_ATTEMPTS", 0
    )


def make_endpoint(tag: str, status: int = UP) -> dict:
    return {"tag": tag, "status": status}


def make_pinned_llm(model: str, endpoint_slug: str) -> GeneralLlm:
    return GeneralLlm(
        model=f"openrouter/{model}",
        allowed_tries=1,
        **make_openrouter_provider_pin(endpoint_slug),
    )


def make_pin(
    *endpoint_slugs: str,
    bot_name: str = "METAC_TEST",
    model: str = "lab/model",
    llm: GeneralLlm | None = None,
) -> ProviderPin:
    return ProviderPin(
        bot_name=bot_name,
        llm_purpose="default",
        model=model,
        endpoint_slugs=endpoint_slugs,
        llm=llm or make_pinned_llm(model, endpoint_slugs[0]),
    )


def mock_invoke_failing_for_models(mocker: Mock, failing_models: set[str]) -> list[str]:
    invoked_models: list[str] = []

    async def fake_invoke(
        self: GeneralLlm, prompt: str, system_prompt: str | None = None
    ) -> str:
        invoked_models.append(self.model)
        if self.model in failing_models:
            raise litellm.NotFoundError(
                message="OpenrouterException - Model not found",
                model=self.model,
                llm_provider="openrouter",
            )
        return "OK"

    mocker.patch.object(GeneralLlm, "invoke", new=fake_invoke)
    return invoked_models


def make_response_without_serving_provider() -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                message=Message(role="assistant", content="OK"),
                finish_reason="stop",
                index=0,
            )
        ],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


def test_bare_provider_slug_matches_all_of_that_providers_endpoints() -> None:
    endpoints = [
        make_endpoint("minimax"),
        make_endpoint("minimax/highspeed"),
        make_endpoint("minimaxi"),
    ]
    matching = endpoints_matching_slug("minimax", endpoints)
    assert [endpoint["tag"] for endpoint in matching] == [
        "minimax",
        "minimax/highspeed",
    ]


def test_precision_slug_does_not_match_other_precisions() -> None:
    endpoints = [make_endpoint("deepinfra/fp4"), make_endpoint("baseten/fp4/us")]
    assert endpoints_matching_slug("deepinfra/fp8", endpoints) == []
    assert endpoints_matching_slug("baseten/fp4", endpoints) == [
        make_endpoint("baseten/fp4/us")
    ]


def test_check_pin_reports_delisted_and_down_slugs_separately() -> None:
    endpoints = [make_endpoint("crusoe/bf16"), make_endpoint("deepinfra/bf16", DOWN)]
    result = check_pin(
        make_pin("akashml/bf16", "crusoe/bf16", "deepinfra/bf16"), endpoints
    )
    assert result.missing_slugs == ["akashml/bf16"]
    assert result.down_slugs == ["deepinfra/bf16"]
    assert result.is_broken


def test_check_pin_passes_when_every_slug_is_listed_and_up() -> None:
    endpoints = [make_endpoint("crusoe/bf16"), make_endpoint("dekallm/bf16")]
    result = check_pin(make_pin("crusoe/bf16", "dekallm/bf16"), endpoints)
    assert result.missing_slugs == []
    assert result.down_slugs == []
    assert not result.is_broken


def test_check_pin_treats_unlisted_model_as_every_slug_missing() -> None:
    result = check_pin(make_pin("deepinfra/fp8", "together"), [])
    assert result.missing_slugs == ["deepinfra/fp8", "together"]


def test_broken_pin_summary_ends_with_one_line_per_broken_bot() -> None:
    broken_results = [
        check_pin(
            make_pin("coreweave/fp8", bot_name=bot_name),
            [make_endpoint("siliconflow/fp8")],
        )
        for bot_name in ["METAC_BOT_A", "METAC_BOT_B"]
    ]

    summary = summarize_broken_pins(broken_results, total_pin_count=31)

    assert summary.startswith("2 of 31 provider pins are broken")
    assert summary.splitlines()[-2:] == [
        "  - METAC_BOT_A (default, lab/model, pinned to coreweave/fp8): no longer listed: coreweave/fp8",
        "  - METAC_BOT_B (default, lab/model, pinned to coreweave/fp8): no longer listed: coreweave/fp8",
    ]


def test_listed_pin_failing_live_call_is_named_in_summary(mocker: Mock) -> None:
    mock_invoke_failing_for_models(mocker, {"openrouter/lab/broken-model"})
    results = [
        check_pin(
            make_pin("together", bot_name="METAC_BROKEN", model="lab/broken-model"),
            [make_endpoint("together")],
        ),
        check_pin(
            make_pin("modal/nvfp4", bot_name="METAC_HEALTHY", model="lab/ok-model"),
            [make_endpoint("modal/nvfp4")],
        ),
    ]

    results = add_live_call_errors(results)

    broken_results = [result for result in results if result.is_broken]
    assert [result.pin.bot_name for result in broken_results] == ["METAC_BROKEN"]
    summary = summarize_broken_pins(broken_results, total_pin_count=len(results))
    assert summary.splitlines()[-1] == (
        "  - METAC_BROKEN (default, lab/broken-model, pinned to together): "
        "live call failed: NotFoundError: litellm.NotFoundError: OpenrouterException - Model not found"
    )


def test_bots_sharing_an_llm_config_are_probed_once_and_all_named(
    mocker: Mock,
) -> None:
    invoked_models = mock_invoke_failing_for_models(mocker, {"openrouter/lab/model"})
    results = [
        check_pin(
            make_pin(
                "together",
                bot_name=bot_name,
                llm=make_pinned_llm("lab/model", "together"),
            ),
            [make_endpoint("together")],
        )
        for bot_name in ["METAC_BOT_A", "METAC_BOT_B"]
    ]

    results = add_live_call_errors(results)

    assert invoked_models == ["openrouter/lab/model"] * LIVE_PROBE_ATTEMPTS
    assert all(result.live_call_error for result in results)


def test_unlisted_pins_are_not_called_or_double_reported(mocker: Mock) -> None:
    invoked_models = mock_invoke_failing_for_models(mocker, {"openrouter/lab/model"})
    results = [check_pin(make_pin("together"), [make_endpoint("modal/nvfp4")])]

    results = add_live_call_errors(results)

    assert invoked_models == []
    assert results[0].describe_problems() == "no longer listed: together"


async def test_probe_fails_when_response_has_no_serving_provider(
    mocker: Mock,
) -> None:
    mocker.patch(
        "forecasting_tools.ai_models.general_llm.acompletion",
        AsyncMock(return_value=make_response_without_serving_provider()),
    )

    error = await probe_pinned_llm(make_pin("together"))

    assert error is not None
    assert "pinned to ['together']" in error
    assert "served by provider 'None'" in error


async def test_probe_passes_when_a_retry_is_served_after_a_rate_limit(
    mocker: Mock,
) -> None:
    attempt_count = 0

    async def rate_limited_once_invoke(
        self: GeneralLlm, prompt: str, system_prompt: str | None = None
    ) -> str:
        nonlocal attempt_count
        attempt_count += 1
        if attempt_count == 1:
            raise litellm.RateLimitError(
                message="temporarily rate-limited upstream",
                model=self.model,
                llm_provider="openrouter",
            )
        return "OK"

    mocker.patch.object(GeneralLlm, "invoke", new=rate_limited_once_invoke)

    error = await probe_pinned_llm(make_pin("deepinfra/fp4"))

    assert error is None
    assert attempt_count == 2


async def test_probe_reports_a_hung_host_as_a_timeout(
    mocker: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def never_answering_invoke(
        self: GeneralLlm, prompt: str, system_prompt: str | None = None
    ) -> str:
        await asyncio.sleep(60)
        return "OK"

    mocker.patch.object(GeneralLlm, "invoke", new=never_answering_invoke)
    monkeypatch.setattr(
        check_openrouter_provider_pins, "LIVE_PROBE_TIMEOUT_SECONDS", 0.01
    )

    error = await probe_pinned_llm(make_pin("together"))

    assert error == "no answer within 0.01s"


def test_error_description_keeps_first_line_and_truncates() -> None:
    multi_line_error = RuntimeError("first line\nsecond line")
    long_error = RuntimeError("x" * 1000)

    assert describe_error(multi_line_error) == "RuntimeError: first line"
    assert len(describe_error(long_error)) == 303
    assert describe_error(TimeoutError()) == "TimeoutError"


def test_live_check_without_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        main(live=True)


def test_collect_provider_pins_only_includes_active_bots() -> None:
    bot_dict = get_default_bot_dict()
    pins = collect_provider_pins()

    assert pins
    for pin in pins:
        assert bot_dict[pin.bot_name].tournaments
        assert not pin.model.startswith("openrouter/")
        assert pin.endpoint_slugs
        assert pin.llm.model == f"openrouter/{pin.model}"
