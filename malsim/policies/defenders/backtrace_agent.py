"""Defend observed attack steps with structurally feasible prerequisites."""

from __future__ import annotations

from collections.abc import Set
from typing import Any, TYPE_CHECKING

from malsim.mal_simulator.graph_utils import node_reward
from malsim.mal_simulator.observability import node_is_observable
from malsim.mal_simulator.ttc_utils import get_pre_enabled_defenses

if TYPE_CHECKING:
    from maltoolbox.attackgraph import AttackGraphNode
    from malsim.mal_simulator import DefenderState

import logging

logger = logging.getLogger(__name__)


class BackTrackDefender:
    """Enable the cheapest available defense with a feasible observed child.

    Entry points may be step names (fullAccess) or full names (Host:fullAccess).
    If none are configured, assume parentless attack steps are possible entries.
    """

    def __init__(self, agent_config: dict[str, Any], **_: Any):
        entry_points = agent_config.get('entry_points')
        if isinstance(entry_points, str):
            entry_points = [entry_points]
        if entry_points is not None and (
            not isinstance(entry_points, (list, tuple, set, frozenset))
            or not all(isinstance(name, str) and name.strip() for name in entry_points)
        ):
            raise ValueError(
                'entry_points must be an attack step name or a collection of names'
            )
        if entry_points is None:
            logger.warning(
                'BackTrackDefender has no "entry_points" configured, '
                'only attack steps without parents are assumed to be '
                'entry points. Defender may ignore all observed steps!'
            )
        self.entry_points: Set[str] | None = (
            frozenset(entry_points) if entry_points is not None else None
        )

    def get_next_action(
        self, agent_state: DefenderState, **kwargs: Any
    ) -> AttackGraphNode | None:
        graph = agent_state.sim_state.attack_graph
        if self.entry_points is not None:
            unknown = self.entry_points - {
                name for n in graph.attack_steps for name in (n.name, n.full_name)
            }
            if unknown:
                raise ValueError(f'Unknown attack entry points: {sorted(unknown)}')

        rule = agent_state.settings.observable_steps
        observable_nodes = {
            node.full_name
            for node in graph.attack_steps
            if not rule or node_is_observable(rule, node)
        }
        observed_nodes = agent_state.observed_nodes

        proven: set[AttackGraphNode] = set()
        feasible_alerts = {
            node
            for node in observed_nodes
            if step_is_possible(
                node,
                observed_nodes,
                observable_nodes,
                entry_points=self.entry_points,
                proven=proven,
            )
        }

        # The action surface is ONLY a legal-action mask; it is not evidence
        # about whether any observed attack step could have occurred.

        assets_with_attack_steps = {
            node.model_asset for node in feasible_alerts if node.model_asset is not None
        }

        defense_candidates = {
            node
            for node in agent_state.action_surface
            if node.model_asset in assets_with_attack_steps
            and node not in agent_state.performed_nodes
        }

        # sort by cost, then by reward, then by name for deterministic tie-breaking
        sorted_candidates = sorted(
            defense_candidates,
            key=lambda node: (
                node_reward(node, agent_state.settings.rewards),
                node.full_name,
            ),
        )

        # select chepest defense
        selected_defense = sorted_candidates[0] if sorted_candidates else None
        return selected_defense


def step_is_possible(
    node: AttackGraphNode,
    observed_nodes: Set[AttackGraphNode],
    observable_nodes: Set[str],
    already_checked: Set[AttackGraphNode] = frozenset(),
    *,
    entry_points: Set[str] | None = None,
    proven: set[AttackGraphNode] | None = None,
) -> bool:
    """Check feasibility recursively, using observations and static graph data.

    AND steps require all attack parents; OR steps require at least one.
    Static defense and existence conditions can block AND steps. This check
    does not use MAL's derived necessity mapping. The proven cache is valid
    only for one observation set and static graph configuration.
    """
    if node in already_checked or node.type not in ('and', 'or'):
        return False
    if node.full_name in observable_nodes and node not in observed_nodes:
        return False
    if proven is None:
        proven = set()
    if node in proven:
        return True

    # Entry points may be compromised without reaching their parents.
    if (entry_points is None and not node.parents) or (
        entry_points is not None
        and (node.name in entry_points or node.full_name in entry_points)
    ):
        proven.add(node)
        return True

    attack_parents = [p for p in node.parents if p.type in ('and', 'or')]
    if not attack_parents:
        return False  # A non-entry step needs a reachable attack parent.

    if node.type == 'and' and any(
        (p.type == 'exist' and p.existence_status is False)
        or (p.type == 'notExist' and p.existence_status is True)
        or (p.type == 'defense' and get_pre_enabled_defenses([p], sample=False))
        for p in node.parents
    ):
        return False  # A static condition blocks this AND step.

    # Keep cycle detection local to the current path, not sibling branches.
    path = already_checked | {node}
    parent_checks = (
        step_is_possible(
            parent,
            observed_nodes,
            observable_nodes,
            path,
            entry_points=entry_points,
            proven=proven,
        )
        for parent in attack_parents
    )
    feasible = all(parent_checks) if node.type == 'and' else any(parent_checks)

    # Cache successes only; a cycle-dependent failure may be feasible from
    # another recursion path. Never mark an alert as true just because it exists.
    if feasible:
        proven.add(node)
    return feasible
