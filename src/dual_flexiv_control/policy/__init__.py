"""Online policy eval: shape observations for a policy server, execute actions.

The eval path (``runtime.phase=eval``) mirrors collection in reverse: observe
proprio + cameras software-synchronised, hand the policy the same LeRobot-keyed
frame it was trained on, and post the returned joint targets on the control
channel.

* :class:`ObservationBuilder` — config -> canonical (training-frame) observation.
* :class:`PolicyEndpointAdapter` / :func:`register_adapter` — pluggable endpoint
  mappings per policy-server family (:class:`OpenPIEndpointAdapter` ships first).
* :class:`WebsocketTransport` / :class:`RemotePolicy` — the openpi msgpack-numpy
  websocket protocol; :class:`HoldPolicy` — serverless stand-still smoke test.
* :class:`CodePolicy` — code as policy: a local program's ``run(robot)``
  generator yields the action rows (``policy.kind=code``).
* :class:`DFCStateActionLayout` — the canonical state/action contract and slices.
* :class:`EvalLoop` — the reusable rollout core (testable in-process).
* :class:`EvalNode` — the spawned-process node wired into the live system.
"""

from ..layout import DFCStateActionLayout
from .adapter import AcmeEndpointAdapter
from .adapter import OpenPIEndpointAdapter
from .adapter import PolicyEndpointAdapter
from .adapter import build_adapter
from .adapter import register_adapter
from .client import AcmeHttpTransport
from .client import HoldPolicy
from .client import Policy
from .client import PolicyError
from .client import PolicyUnavailable
from .client import RemotePolicy
from .client import WebsocketTransport
from .client import build_policy
from .client import probe_policy_metadata
from .client import validate_rtc_server_metadata
from .code import CodePolicy
from .code import CodePolicyError
from .contract import policy_contract_from_metadata
from .contract import validate_runtime_policy_contract
from .loop import EvalLoop
from .loop import EvalNode
from .loop import eef_horizon_stream_name
from .loop import horizon_stream_name
from .loop import raw_prediction_stream_name
from .observation import ObservationBuilder
from .recording import EvalFrameBuilder
from .recording import eval_repo_id
from .recording import evaluation_metadata
from .rl import DEFAULT_RL_PROPRIO_SIGNALS
from .rl import RLStep
from .rl import RLStepBuilder

__all__ = [
    "AcmeHttpTransport",
    "AcmeEndpointAdapter",
    "CodePolicy",
    "CodePolicyError",
    "DFCStateActionLayout",
    "DEFAULT_RL_PROPRIO_SIGNALS",
    "EvalLoop",
    "EvalNode",
    "EvalFrameBuilder",
    "HoldPolicy",
    "ObservationBuilder",
    "OpenPIEndpointAdapter",
    "Policy",
    "PolicyError",
    "PolicyEndpointAdapter",
    "PolicyUnavailable",
    "RemotePolicy",
    "RLStep",
    "RLStepBuilder",
    "WebsocketTransport",
    "build_policy",
    "probe_policy_metadata",
    "policy_contract_from_metadata",
    "build_adapter",
    "eef_horizon_stream_name",
    "eval_repo_id",
    "evaluation_metadata",
    "horizon_stream_name",
    "raw_prediction_stream_name",
    "register_adapter",
    "validate_runtime_policy_contract",
    "validate_rtc_server_metadata",
]
