from maltoolbox.attackgraph import AttackGraphNode

from malsim.mal_simulator.attacker_state import AttackerState
from malsim.mal_simulator.graph_utils import (
    is_attack_step,
    node_is_blocked,
    node_is_necessary,
)
from malsim.mal_simulator.simulator_state import MalSimulatorState
from malsim.mal_simulator.state_query import node_ttc_value
from malsim.mal_simulator.ttc_utils import TTCDist


def ttc_values_for_path(
    attacker_state: AttackerState,
) -> dict[AttackGraphNode, float]:
    """Weighting based on TTC for attack paths."""
    try:
        ttc_values = {
            n: node_ttc_value(attacker_state, n)
            for n in attacker_state.sim_state.attack_graph.nodes.values()
            if n.type in ('or', 'and')
        }
    except ValueError:
        ttc_values = {
            n: TTCDist.from_dict(n.ttc).expected_value if n.ttc is not None else 0
            for n in attacker_state.sim_state.attack_graph.nodes.values()
            if n.type in ('or', 'and')
        }
    ttc_values = {
        node: max(ttc - attacker_state.num_attempts.get(node, 0), 0.0)
        for node, ttc in ttc_values.items()
    }
    return ttc_values


def is_viable_step(attacker_state: AttackerState, node: AttackGraphNode) -> bool:
    """Whether `node` is an attack step the attacker has performed or can
    still perform"""
    return is_attack_step(node) and (
        node in attacker_state.performed_nodes
        or not (
            node in attacker_state.impossible_steps
            or node_is_blocked(attacker_state.sim_state, node)
        )
    )


def viable_ttc_values(attacker_state: AttackerState) -> dict[AttackGraphNode, float]:
    """`ttc_values_for_path` of the steps that pass `is_viable_step`"""
    return {
        node: ttc
        for node, ttc in ttc_values_for_path(attacker_state).items()
        if is_viable_step(attacker_state, node)
    }


def required_parents(
    sim_state: MalSimulatorState, node: AttackGraphNode
) -> list[AttackGraphNode]:
    """The parent attack steps an AND-step needs, sorted by id: those that
    are necessary"""
    return sorted(
        (
            p
            for p in node.parents
            if is_attack_step(p) and node_is_necessary(sim_state, p)
        ),
        key=lambda p: p.id,
    )
