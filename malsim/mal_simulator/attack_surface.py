from __future__ import annotations
from typing import TYPE_CHECKING
from collections import deque
from collections.abc import MutableSet, Set

from malsim.config.node_property_rule import NodePropertyRule
from malsim.config.sim_settings import AttackSurfaceSettings
from malsim.mal_simulator.graph_utils import (
    node_is_actionable,
    node_is_live,
    node_is_necessary,
    node_is_traversable,
)

if TYPE_CHECKING:
    from maltoolbox.attackgraph import AttackGraphNode
    from malsim.mal_simulator.simulator_state import MalSimulatorState


def get_effects_of_attack_step(
    sim_state: MalSimulatorState,
    attack_step: AttackGraphNode,
    performed_nodes: Set[AttackGraphNode],
) -> Set[AttackGraphNode]:
    """Get nodes performed as a consequence of `attack_step` being compromised"""
    performed = set(performed_nodes) | {attack_step}
    effects: MutableSet[AttackGraphNode] = set()
    if not node_is_live(sim_state, attack_step):
        # Only consider nodes that still exist in the attack graph.
        return frozenset(effects)
    potential_effects = deque(
        n for n in attack_step.children if n.causal_mode == 'effect'
    )
    while potential_effects:
        effect = potential_effects.popleft()
        has_visited = performed | set(effects)

        if (
            effect not in has_visited
            or not sim_state.settings.attack_surface.skip_compromised
        ) and node_is_traversable(sim_state, has_visited, effect):
            effects.add(effect)
            potential_effects += (
                n for n in effect.children if n.causal_mode == 'effect'
            )
    return frozenset(effects)


def get_attack_surface(
    settings: AttackSurfaceSettings,
    sim_state: MalSimulatorState,
    actionability: NodePropertyRule[bool] | None,
    performed_nodes: Set[AttackGraphNode],
    from_nodes: Set[AttackGraphNode] | None = None,
) -> Set[AttackGraphNode]:
    """
    Calculate the attack surface of the attacker.
    If from_nodes are provided only calculate the attack surface
    stemming from those nodes, otherwise use all performed_nodes.
    The attack surface includes all of the traversable children nodes.

    Arguments:
    agent_name      - the agent to get attack surface for
    performed_nodes - the nodes the agent has performed
    from_nodes      - the nodes to calculate the attack surface from

    """

    from_nodes = from_nodes if from_nodes is not None else performed_nodes

    skip_compromised = settings.skip_compromised
    skip_unnecessary = settings.skip_unnecessary

    def uncompromised(node: AttackGraphNode) -> bool:
        return node not in performed_nodes

    def necessary(node: AttackGraphNode) -> bool:
        return node_is_necessary(sim_state, node)

    def actionable(node: AttackGraphNode) -> bool:
        return node_is_actionable(actionability, node)

    def traversable(node: AttackGraphNode) -> bool:
        return node_is_traversable(sim_state, performed_nodes, node)

    def in_attack_surface(node: AttackGraphNode) -> bool:
        # Nodes marked as effects are not actions/attacks
        is_action = node.causal_mode != 'effect'
        return (
            is_action
            and (uncompromised(node) if skip_compromised else True)
            and (necessary(node) if skip_unnecessary else True)
            and actionable(node)
            and traversable(node)
        )

    # A performed node that deleted its own backing asset (a dyna-MAL
    # model effect targeting `self`) is no longer live: the core always
    # keeps a *live* node's children/parents correctly unlinked from
    # anything removed, but a dead node's own `.children` is only the
    # frozen pre-removal snapshot mal-toolbox keeps so `performed_nodes`
    # can still hold a readable reference to it - never a source of new
    # live actions.
    live_from_nodes = (node for node in from_nodes if node_is_live(sim_state, node))
    from_node_children = {
        node for parent in live_from_nodes for node in parent.children
    }
    return frozenset(filter(in_attack_surface, from_node_children))
