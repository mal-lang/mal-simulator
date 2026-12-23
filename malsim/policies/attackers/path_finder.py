"""An attacker that follows TTC-weighted shortest paths to its goals"""

from __future__ import annotations
from collections.abc import Mapping
from typing import Any, TYPE_CHECKING
import heapq
import math

from malsim.mal_simulator.attacker_state import AttackerState
from malsim.policies.decision_agent import DecisionAgent
from malsim.policies.utils.helpers import required_parents, viable_ttc_values

if TYPE_CHECKING:
    from malsim.mal_simulator import AgentState
    from maltoolbox.attackgraph import AttackGraphNode


class PathFinderAttacker(DecisionAgent):
    """
    An attacker with full information of the attack graph, adapted from the
    `PathFinderAttacker` of https://github.com/KTH-SSAS/cyber-attack-simulator

    It orders its goals by the cost of reaching them, then attacks one goal
    at a time along the path of lowest TTC, taking the parents of
    AND-steps on the way. It replans after every performed step, moves on to
    the next goal when a goal is reached or becomes unreachable, and stops
    when no goals are left.

    Args:
    agent_config - dict with settings (none are used)
    """

    def __init__(self, agent_config: dict[str, Any] | None = None):
        self.current_goal: AttackGraphNode | None = None
        self.current_path: list[AttackGraphNode] = []

    def get_next_action(
        self, agent_state: AgentState, **kwargs: Any
    ) -> AttackGraphNode | None:
        """Return the next step towards the current goal, or None when done"""
        assert isinstance(agent_state, AttackerState)
        assert agent_state.goals and len(agent_state.goals) > 0, (
            f'{type(self).__name__} needs a goal set.'
        )
        unreached_goals = agent_state.goals - agent_state.performed_nodes
        weights: dict[AttackGraphNode, float] | None = None
        searches: dict[
            tuple[AttackGraphNode, frozenset[AttackGraphNode]],
            tuple[dict[AttackGraphNode, float], dict[AttackGraphNode, AttackGraphNode]],
        ] = {}

        if self.current_goal is None or self.current_goal not in unreached_goals:
            goal_weights = current_ttc(agent_state)
            weights = goal_weights
            self.current_goal = min(
                unreached_goals,
                key=lambda goal: (
                    path_cost(goal_weights, agent_state, goal, searches),
                    goal.id,
                ),
                default=None,
            )
            if self.current_goal is None:
                return None

        if (
            len(self.current_path) > 0
            and self.current_path[0] in agent_state.performed_nodes
        ):
            self.current_path.pop(0)

        if (
            len(self.current_path) > 0
            and self.current_path[0] in agent_state.action_surface
        ):
            action = self.current_path[0]
        else:
            if weights is None:
                weights = current_ttc(agent_state)
            path = find_path_to(weights, agent_state, self.current_goal, searches)
            if path is None:
                return None
            self.current_path = path
            assert self.current_goal in self.current_path, (
                'Currently targeted goal is not in attacker path.'
            )
            action = self.current_path[0]
        return action


def current_ttc(agent_state: AttackerState) -> dict[AttackGraphNode, float]:
    """TTC left of each attack step the attacker has performed or can still
    perform, 0 for performed steps"""
    ttc_values = viable_ttc_values(agent_state)
    ttc_values.update(
        {node: 0.0 for node in agent_state.performed_nodes if node in ttc_values}
    )
    return ttc_values


def reverse_dijkstra(
    target: AttackGraphNode,
    weights: Mapping[AttackGraphNode, float],
    excluded: frozenset[AttackGraphNode] = frozenset(),
) -> tuple[dict[AttackGraphNode, float], dict[AttackGraphNode, AttackGraphNode]]:
    """Search the attack graph backwards from `target`, through the steps in
    `weights` that are not `excluded`, for the cheapest path from every step
    that can reach it. A path costs the weight of each of its steps after
    the first."""
    if target not in weights or target in excluded:
        return {}, {}
    costs = {target: 0.0}
    next_steps: dict[AttackGraphNode, AttackGraphNode] = {}
    visited: set[AttackGraphNode] = set()
    queue = [(0.0, target.id, target)]
    while queue:
        cost, _, node = heapq.heappop(queue)
        if node in visited:
            continue
        visited.add(node)
        for parent in node.parents:
            if parent not in weights or parent in excluded or parent in visited:
                continue
            parent_cost = cost + weights[node]
            if parent_cost < costs.get(parent, math.inf):
                costs[parent] = parent_cost
                next_steps[parent] = node
                heapq.heappush(queue, (parent_cost, parent.id, parent))
    return costs, next_steps


def path_cost(
    weights: Mapping[AttackGraphNode, float],
    agent_state: AttackerState,
    target: AttackGraphNode,
    searches: dict[
        tuple[AttackGraphNode, frozenset[AttackGraphNode]],
        tuple[dict[AttackGraphNode, float], dict[AttackGraphNode, AttackGraphNode]],
    ]
    | None = None,
) -> float:
    """Return the summed weight of the steps to `target`, inf if there is none"""
    path = find_path_to(weights, agent_state, target, searches)
    return math.inf if path is None else sum(weights[step] for step in path)


def find_path_to(
    weights: Mapping[AttackGraphNode, float],
    agent_state: AttackerState,
    target: AttackGraphNode,
    searches: dict[
        tuple[AttackGraphNode, frozenset[AttackGraphNode]],
        tuple[dict[AttackGraphNode, float], dict[AttackGraphNode, AttackGraphNode]],
    ]
    | None = None,
) -> list[AttackGraphNode] | None:
    """Return the unperformed steps to take, in order, to reach `target`.
    `searches` caches reverse searches between calls with the same
    `weights`."""
    performed = agent_state.performed_nodes
    if searches is None:
        searches = {}

    def extend_to(
        target: AttackGraphNode,
        path: tuple[AttackGraphNode, ...],
        expanding: frozenset[AttackGraphNode],
    ) -> tuple[AttackGraphNode, ...] | None:
        """`path` extended with the cheapest feasible path to `target` that
        avoids the AND-steps in `expanding`"""
        if (target, expanding) not in searches:
            searches[target, expanding] = reverse_dijkstra(target, weights, expanding)
        costs, next_steps = searches[target, expanding]
        starts = sorted(
            (s for s in performed if s in costs), key=lambda s: (costs[s], s.id)
        )
        for start in starts:
            node, extended = start, extend_with(start, path, expanding)
            while extended is not None and node in next_steps:
                node = next_steps[node]
                extended = extend_with(node, extended, expanding)
            if extended is not None:
                return extended
        return None

    def extend_with(
        node: AttackGraphNode,
        path: tuple[AttackGraphNode, ...],
        expanding: frozenset[AttackGraphNode],
    ) -> tuple[AttackGraphNode, ...] | None:
        """`path` extended with `node`, after paths to its parents if an AND-step"""
        if node in path:
            return path
        if node.type == 'and' and node not in performed:
            if node in expanding:
                return None
            for parent in required_parents(agent_state.sim_state, node):
                if parent not in path:
                    extended = extend_to(parent, path, expanding | {node})
                    if extended is None:
                        return None
                    path = extended
        return (*path, node)

    path = extend_to(target, (), frozenset())
    return None if path is None else [step for step in path if step not in performed]
