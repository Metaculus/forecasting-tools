"""
Checks every active bot's OpenRouter provider pin. Pins disallow fallbacks, so a pinned endpoint that OpenRouter
stops listing, or that stays listed but fails every call, makes the bot's calls fail.
The listing check is free. `--live` also sends each pinned LLM one tiny prompt (about $0.02 in total), since a host
can stay listed while returning errors. The script exits non-zero when any pin is broken.

Run from the repo root: `uv run python -m scripts.check_openrouter_provider_pins [--live]`
"""

import argparse
import asyncio
import logging
import os
import sys
from dataclasses import dataclass, field, replace

import requests

from forecasting_tools.ai_models.general_llm import GeneralLlm
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
    MonetaryCostManager,
)
from run_bots import get_default_bot_dict

logger = logging.getLogger(__name__)

OPENROUTER_MODEL_PREFIX = "openrouter/"
OPENROUTER_ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/{model}/endpoints"
LIVE_PROBE_PROMPT = "Reply with only the word 'OK'."
LIVE_PROBE_TIMEOUT_SECONDS = 600
LIVE_PROBE_ATTEMPTS = 3
SECONDS_BETWEEN_LIVE_PROBE_ATTEMPTS = 60
LIVE_PROBE_COST_LIMIT_USD = 1.0
MAX_ERROR_DESCRIPTION_LENGTH = 300


@dataclass(frozen=True)
class ProviderPin:
    bot_name: str
    llm_purpose: str
    model: str
    endpoint_slugs: tuple[str, ...]
    llm: GeneralLlm = field(compare=False, repr=False)

    @property
    def llm_config_key(self) -> str:
        return str(self.llm.to_dict())


@dataclass(frozen=True)
class PinCheckResult:
    pin: ProviderPin
    missing_slugs: list[str]
    down_slugs: list[str]
    listed_endpoints: list[dict]
    live_call_error: str | None = None

    @property
    def is_broken(self) -> bool:
        return bool(self.missing_slugs) or self.live_call_error is not None

    def describe_problems(self) -> str:
        problems: list[str] = []
        if self.missing_slugs:
            problems.append(f"no longer listed: {', '.join(self.missing_slugs)}")
        if self.live_call_error is not None:
            problems.append(f"live call failed: {self.live_call_error}")
        return "; ".join(problems)


def collect_provider_pins() -> list[ProviderPin]:
    pins: list[ProviderPin] = []
    for bot_name, config in get_default_bot_dict().items():
        if not config.tournaments or config.bot is None:
            continue
        for purpose, llm_config in config.bot.make_llm_dict().items():
            if llm_config is None:
                continue
            llm = config.bot.get_llm(purpose)
            if not isinstance(llm, GeneralLlm):
                continue
            extra_body = llm.litellm_kwargs.get("extra_body") or {}
            provider = extra_body.get("provider") or {}
            endpoint_slugs = provider.get("order")
            if not endpoint_slugs or provider.get("allow_fallbacks", True):
                continue
            if not llm.model.startswith(OPENROUTER_MODEL_PREFIX):
                raise ValueError(
                    f"{bot_name} ({purpose}) pins providers for non-OpenRouter model {llm.model}"
                )
            pins.append(
                ProviderPin(
                    bot_name=bot_name,
                    llm_purpose=purpose,
                    model=llm.model.removeprefix(OPENROUTER_MODEL_PREFIX),
                    endpoint_slugs=tuple(endpoint_slugs),
                    llm=llm,
                )
            )
    return pins


def endpoints_matching_slug(slug: str, endpoints: list[dict]) -> list[dict]:
    """
    OpenRouter matches a provider slug to endpoint tags by prefix, so a bare provider slug
    like "minimax" also covers "minimax/highspeed".
    """
    return [
        endpoint
        for endpoint in endpoints
        if endpoint["tag"] == slug or endpoint["tag"].startswith(f"{slug}/")
    ]


def check_pin(pin: ProviderPin, endpoints: list[dict]) -> PinCheckResult:
    missing_slugs: list[str] = []
    down_slugs: list[str] = []
    for slug in pin.endpoint_slugs:
        matching = endpoints_matching_slug(slug, endpoints)
        if not matching:
            missing_slugs.append(slug)
        elif all(endpoint["status"] < 0 for endpoint in matching):
            down_slugs.append(slug)
    return PinCheckResult(
        pin=pin,
        missing_slugs=missing_slugs,
        down_slugs=down_slugs,
        listed_endpoints=endpoints,
    )


def fetch_endpoints(model: str) -> list[dict]:
    response = requests.get(OPENROUTER_ENDPOINTS_URL.format(model=model), timeout=30)
    if response.status_code == 404:
        logger.error(f"OpenRouter no longer lists model {model}")
        return []
    response.raise_for_status()
    return response.json()["data"]["endpoints"]


def describe_endpoints(endpoints: list[dict]) -> str:
    if not endpoints:
        return "none"
    return ", ".join(
        f"{endpoint['tag']} ({'up' if endpoint['status'] >= 0 else 'down'})"
        for endpoint in endpoints
    )


def describe_error(error: Exception) -> str:
    message_lines = str(error).strip().splitlines()
    if not message_lines:
        return type(error).__name__
    description = f"{type(error).__name__}: {message_lines[0]}"
    if len(description) > MAX_ERROR_DESCRIPTION_LENGTH:
        return description[:MAX_ERROR_DESCRIPTION_LENGTH] + "..."
    return description


async def call_until_served(pin: ProviderPin, label: str) -> None:
    """
    Hosts briefly rate-limit or error (e.g. upstream 429s), so a pin only counts as broken
    when every attempt fails. A pinned GeneralLlm raises unless its pinned host served the call.
    """
    for attempt in range(1, LIVE_PROBE_ATTEMPTS + 1):
        try:
            await pin.llm.invoke(LIVE_PROBE_PROMPT)
            return
        except Exception as error:
            if attempt == LIVE_PROBE_ATTEMPTS:
                raise
            logger.warning(
                f"{label}: attempt {attempt} of {LIVE_PROBE_ATTEMPTS} failed ({describe_error(error)}). "
                f"Retrying in {SECONDS_BETWEEN_LIVE_PROBE_ATTEMPTS}s"
            )
            await asyncio.sleep(SECONDS_BETWEEN_LIVE_PROBE_ATTEMPTS)


async def probe_pinned_llm(pin: ProviderPin) -> str | None:
    """
    Returns why the pinned LLM failed to answer a tiny prompt, or None if it answered.
    """
    label = f"{pin.model} via {', '.join(pin.endpoint_slugs)}"
    try:
        await asyncio.wait_for(
            call_until_served(pin, label), timeout=LIVE_PROBE_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        error_description = f"no answer within {LIVE_PROBE_TIMEOUT_SECONDS}s"
    except Exception as error:
        error_description = describe_error(error)
    else:
        logger.info(f"{label}: served a live call")
        return None
    logger.error(f"{label}: live call failed: {error_description}")
    return error_description


async def probe_pinned_llms(pins: list[ProviderPin]) -> list[str | None]:
    with MonetaryCostManager(LIVE_PROBE_COST_LIMIT_USD) as cost_manager:
        errors = await asyncio.gather(*(probe_pinned_llm(pin) for pin in pins))
    logger.info(f"Live calls cost ${cost_manager.current_usage:.4f} in total")
    return list(errors)


def add_live_call_errors(results: list[PinCheckResult]) -> list[PinCheckResult]:
    """
    Calls each distinct pinned LLM config once and attaches any failure to every pin that shares it.
    Pins already failing the listing check are skipped, since their calls can only fail.
    """
    pins_by_config_key = {
        result.pin.llm_config_key: result.pin
        for result in results
        if not result.missing_slugs
    }
    logger.info(
        f"Sending one tiny prompt to each of {len(pins_by_config_key)} listed pinned LLMs "
        f"(up to {LIVE_PROBE_ATTEMPTS} attempts each, within {LIVE_PROBE_TIMEOUT_SECONDS}s)"
    )
    errors = asyncio.run(probe_pinned_llms(list(pins_by_config_key.values())))
    error_by_config_key = dict(zip(pins_by_config_key, errors))
    return [
        replace(
            result,
            live_call_error=error_by_config_key.get(result.pin.llm_config_key),
        )
        for result in results
    ]


def check_all_pins(live: bool) -> list[PinCheckResult]:
    pins = collect_provider_pins()
    models = sorted({pin.model for pin in pins})
    logger.info(
        f"Checking {len(pins)} provider pins across {len(models)} models are listed on OpenRouter"
    )
    endpoints_by_model = {model: fetch_endpoints(model) for model in models}
    results = [check_pin(pin, endpoints_by_model[pin.model]) for pin in pins]
    if live:
        results = add_live_call_errors(results)
    return results


def describe_pin(pin: ProviderPin) -> str:
    return f"{pin.bot_name} ({pin.llm_purpose}, {pin.model}, pinned to {', '.join(pin.endpoint_slugs)})"


def summarize_broken_pins(
    broken_results: list[PinCheckResult], total_pin_count: int
) -> str:
    broken_pin_lines = "\n".join(
        f"  - {describe_pin(result.pin)}: {result.describe_problems()}"
        for result in broken_results
    )
    return (
        f"{len(broken_results)} of {total_pin_count} provider pins are broken "
        "(endpoint no longer listed on OpenRouter, or listed but failing live calls). "
        "Re-pin each with make_openrouter_provider_pin in run_bots.py. Bots with broken pins:\n"
        f"{broken_pin_lines}"
    )


def main(live: bool) -> int:
    if live and not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "--live needs OPENROUTER_API_KEY set. In CI it comes from the repository secret named in the workflow."
        )
    results = check_all_pins(live)
    for result in results:
        label = describe_pin(result.pin)
        if result.is_broken:
            logger.error(
                f"{label}: {result.describe_problems()}. "
                f"Listed endpoints: {describe_endpoints(result.listed_endpoints)}"
            )
        elif result.down_slugs:
            logger.warning(f"{label}: currently down: {', '.join(result.down_slugs)}")
        else:
            logger.info(f"{label}: OK")

    broken_results = [result for result in results if result.is_broken]
    if broken_results:
        logger.error(summarize_broken_pins(broken_results, len(results)))
        return 1
    checked_conditions = "listed on OpenRouter and served a live call"
    if not live:
        checked_conditions = "listed on OpenRouter (live calls not checked)"
    logger.info(f"All {len(results)} provider pins are {checked_conditions}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also send each pinned LLM one tiny prompt (about $0.02 in total). Needs OPENROUTER_API_KEY.",
    )
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    # Building every bot config logs cost-tracking and missing-token warnings that don't concern pins
    logging.getLogger("forecasting_tools").setLevel(logging.ERROR)
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    sys.exit(main(live=arguments.live))
