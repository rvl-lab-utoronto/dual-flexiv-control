"""Resolve and validate the action contract advertised by a policy server.

The action width alone cannot distinguish joint positions from joint velocities:
both deployed bimanual layouts are 16-wide.  This module therefore treats the
semantic policy contract in server metadata as the authority whenever it is
present, and validates it against both DFC's canonical contract and the runtime
layout before any prediction can be executed.
"""

from __future__ import annotations

from collections.abc import Mapping

from ..policy_artifact import PolicyIOContract
from ..policy_artifact import canonical_dfc_policy_contract
from ..policy_artifact import policy_output_space


def policy_contract_from_metadata(
    metadata: object, *, required: bool = False
) -> PolicyIOContract | None:
    """Return the canonical contract embedded in server ``metadata``.

    Current DFC/OpenPI servers expose ``policy_contract`` at the top level and
    inside ``policy_artifact``.  Legacy/external servers may expose neither; those
    retain their explicitly configured controller unless ``required`` is true.
    An advertised contract is never ignored: malformed or non-canonical values
    raise instead of silently falling back to a potentially different action
    meaning.
    """
    if not isinstance(metadata, Mapping):
        if required:
            raise ValueError("policy server did not advertise metadata")
        return None

    payload = metadata.get("policy_contract")
    if payload is None:
        artifact = metadata.get("policy_artifact")
        if isinstance(artifact, Mapping):
            payload = artifact.get("policy_contract")
    if payload is None:
        if required:
            raise ValueError("policy server metadata has no policy_contract")
        return None

    contract = PolicyIOContract.from_dict(payload)
    output = policy_output_space(contract.control_kind)
    expected = canonical_dfc_policy_contract(
        output_space=output.key, action_horizon=contract.action_horizon
    )

    mismatches: list[str] = []
    for label, actual, wanted in (
        ("contract_id", contract.contract_id, expected.contract_id),
        ("state dtype", contract.state.dtype, expected.state.dtype),
        ("state shape", contract.state.shape, expected.state.shape),
        ("state names", contract.state.names, expected.state.names),
        ("state space", contract.state.space, expected.state.space),
        ("action dtype", contract.action.dtype, expected.action.dtype),
        ("action shape", contract.action.shape, expected.action.shape),
        ("action names", contract.action.names, expected.action.names),
        ("action space", contract.action.space, expected.action.space),
        (
            "model action representation",
            contract.model_action_representation,
            expected.model_action_representation,
        ),
        (
            "wire action representation",
            contract.wire_action_representation,
            expected.wire_action_representation,
        ),
        (
            "gripper action representation",
            contract.gripper_action_representation,
            expected.gripper_action_representation,
        ),
    ):
        if actual != wanted:
            mismatches.append(f"{label}={actual!r}, expected {wanted!r}")
    if mismatches:
        raise ValueError(
            "policy server advertised a non-canonical DFC contract: "
            + "; ".join(mismatches)
        )
    return contract


def validate_runtime_policy_contract(contract: PolicyIOContract, control, layout) -> None:
    """Reject a semantic mismatch between an advertised and local contract."""
    mismatches: list[str] = []
    if control.kind != contract.control_kind:
        mismatches.append(
            f"controller kind is {control.kind!r}, server requires "
            f"{contract.control_kind!r}"
        )
    if tuple(layout.state_names) != contract.state.names:
        mismatches.append(
            f"runtime state layout is {tuple(layout.state_names)!r}, server requires "
            f"{contract.state.names!r}"
        )
    if tuple(layout.action_names) != contract.action.names:
        mismatches.append(
            f"runtime action layout is {tuple(layout.action_names)!r}, server requires "
            f"{contract.action.names!r}"
        )
    if mismatches:
        raise ValueError("policy/runtime contract mismatch: " + "; ".join(mismatches))
