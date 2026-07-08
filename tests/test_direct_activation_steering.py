from __future__ import annotations

import pytest

from glass_skull.direct_activation_steering import (
    MAX_DIRECT_ACTIVATION_STEERING_TARGETS,
    build_direct_activation_steering_payload,
)

MAX_TEST_TARGETS = MAX_DIRECT_ACTIVATION_STEERING_TARGETS


def _target_lines(count: int) -> str:
    return "\n".join(f"L{layer}-N803" for layer in range(count))


def test_direct_activation_steering_allows_configured_target_cap() -> None:
    payload = build_direct_activation_steering_payload(
        enabled=True,
        targets=_target_lines(MAX_TEST_TARGETS),
        direction="Toward",
        strength=0.4,
        token_scope="all",
    )

    assert payload is not None
    assert len(payload["targets"]) == MAX_TEST_TARGETS


def test_direct_activation_steering_rejects_more_than_configured_target_cap() -> None:
    with pytest.raises(ValueError, match=f"At most {MAX_TEST_TARGETS} direct activation steering targets"):
        build_direct_activation_steering_payload(
            enabled=True,
            targets=_target_lines(MAX_TEST_TARGETS + 1),
            direction="Toward",
            strength=0.4,
            token_scope="all",
        )
