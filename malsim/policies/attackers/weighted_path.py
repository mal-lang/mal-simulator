from __future__ import annotations
from typing import Any, TYPE_CHECKING
from collections.abc import Callable, Collection, Mapping
from enum import Enum
import random
import logging

from malsim.mal_simulator.graph_utils import is_attack_step
from malsim.mal_simulator.attacker_state import AttackerState
from malsim.policies.decision_agent import DecisionAgent
from malsim.policies.utils.helpers import is_viable_step, ttc_values_for_path
from ..utils.path_validation import validate_attack_paths

if TYPE_CHECKING:
    from malsim.mal_simulator import AgentState
    from maltoolbox.attackgraph import AttackGraphNode

logger = logging.getLogger(__name__)


class Weighting(Enum):
    """How the next step is chosen when the attacker generates paths"""

    UNIFORM = 'uniform'  # random attack step selection
    TTC = 'ttc'  # weight steps by 1/TTC, a TTC below 1 counts as 1


def parse_weighting(config_dict: dict[str, Any]) -> Weighting:
    """Parse the weighting of an agent config dict, validating it."""
    try:
        return Weighting(config_dict.get('weighting', 'ttc'))
    except ValueError as e:
        raise ValueError(
            f'Invalid weighting: {config_dict.get("weighting")}. '
            f'Valid options are: {[w.value for w in Weighting]}'
        ) from e


class WeightedPathAttacker(DecisionAgent):
    """
    An attacker adapted from the paper "Informed Defense: How Attacker
    Profiles Transform Vulnerability Assessments" (Naseer, Fodor and
    Ekstedt, IEEE CSR 2025), https://doi.org/10.1109/CSR64739.2025.11130094

    The attacker attacks one goal at a time, like the single target in the
    paper. To plan an attack on the goal it follows the three-step process
    of the paper:
    1. Generate paths from the performed steps, depth-first with a
       restart from a random performed step at dead ends and a
       stochastic choice of next step, treating AND-steps as OR-steps.
    2. The generated paths that reach the goal are the potentially
       successful paths.
    3. Form truly successful paths from the algorithm `validate_and_nodes_recursively`.

    The paper collects all truly successful paths. The attacker carries out
    the one with the lowest cost. If there is none, it moves on to another
    goal and does not try the goal again.

    Args:
    agent_config - dict with settings:
                   seed            - random seed
                   num_paths       - paths generated when planning
                                     (default 100)
                   step_weight     - cost added to each step on top of
                                     its TTC value when choosing among
                                     truly successful paths (default 1.0)
                   weighting       - `Weighting` of the next step in
                                     the generated paths
                                     (default 'ttc')

    """

    def __init__(self, agent_config: dict[str, Any]):
        seed = agent_config.get('seed')
        self.rng = random.Random(seed)
        self.num_paths = int(agent_config.get('num_paths', 100))
        self.step_weight = float(agent_config.get('step_weight', 1.0))
        self.weighting = parse_weighting(agent_config)
        self.current_goal: AttackGraphNode | None = None
        self.current_path: list[AttackGraphNode] = []
        self.abandoned_goals: set[AttackGraphNode] = set()
        self.last_iteration = 0

    def get_next_action(
        self, agent_state: AgentState, **kwargs: Any
    ) -> AttackGraphNode | None:
        """Return the first step of the path that is in the action surface"""
        assert isinstance(agent_state, AttackerState)

        assert agent_state.goals and len(agent_state.goals) > 0, (
            f'{type(self).__name__} needs a goal set.'
        )
        if agent_state.iteration < self.last_iteration:
            # The simulator was reset
            self.current_goal = None
            self.current_path = []
            self.abandoned_goals.clear()
        self.last_iteration = agent_state.iteration
        goals = agent_state.goals - agent_state.performed_nodes - self.abandoned_goals

        if (
            len(self.current_path) > 0
            and self.current_path[0] in agent_state.performed_nodes
        ):
            self.current_path.pop(0)

        if (
            self.current_goal in goals
            and len(self.current_path) > 0
            and self.current_path[0] in agent_state.action_surface
        ):
            return self.current_path[0]

        while goals:
            if self.current_goal is None or self.current_goal not in goals:
                self.current_goal = self.rng.choice(sorted(goals, key=lambda n: n.id))
            self.current_path = path2goal(
                self.current_goal,
                agent_state,
                self.step_weight,
                self.num_paths,
                self.rng,
                self.weighting,
            )
            if self.current_path:
                assert self.current_goal in self.current_path, (
                    'Currently targeted goal is not in attacker path.'
                )
                return self.current_path[0]
            self.abandoned_goals.add(self.current_goal)
            goals = goals - {self.current_goal}
        return None


def path2goal(
    goal: AttackGraphNode,
    agent_state: AttackerState,
    step_weight: float,
    num_paths: int,
    rng: random.Random,
    weighting: Weighting = Weighting.TTC,
) -> list[AttackGraphNode]:
    """Return the cheapest feasible path to `goal`, or [] if there is none"""
    ttc_values = ttc_values_for_path(agent_state)
    random_paths = (
        random_path(
            agent_state.performed_nodes,
            goal,
            rng,
            lambda node: is_viable_step(agent_state, node),
            weighting,
            ttc_values,
        )
        for _ in range(num_paths)
    )
    potential_successful_paths = [p for p in random_paths if p is not None]
    paths = validate_attack_paths(
        potential_successful_paths, agent_state.sim_state, agent_state.performed_nodes
    )

    return min(
        paths,
        key=lambda path: sum(ttc_values[step] + step_weight for step in path),
        default=[],
    )


def random_path(
    start_nodes: Collection[AttackGraphNode],
    goal: AttackGraphNode,
    rng: random.Random,
    is_viable: Callable[[AttackGraphNode], bool] = is_attack_step,
    weighting: Weighting = Weighting.UNIFORM,
    ttc_values: Mapping[AttackGraphNode, float] | None = None,
) -> list[AttackGraphNode] | None:
    """Generate one path from `start_nodes` until it reaches `goal`

    AND-steps are treated as OR-steps. The attack goes depth-first, picking
    each next child with `weighting`, and restarts from a random step in
    `start_nodes` when it runs out of children. Each step is attacked at
    most once.

    Args:
    start_nodes - steps already performed, which the attack starts from
    goal        - the node the attack ends at
    rng         - random generator for the choices
    is_viable   - only steps for which this returns True are attacked
    weighting   - how the next step is chosen
    ttc_values  - TTC value of each step, needed by `Weighting.TTC`

    Returns: the steps leading to the goal, ending with it, or None if
    the goal was not reached
    """

    def by_id(nodes: Collection[AttackGraphNode]) -> list[AttackGraphNode]:
        return sorted(nodes, key=lambda n: n.id)

    reached = set(start_nodes)
    starts = by_id(reached)
    # The step each performed step was attacked from
    attacked_from: dict[AttackGraphNode, AttackGraphNode] = {}

    def children_left(node: AttackGraphNode) -> list[AttackGraphNode]:
        return [
            child
            for child in by_id(node.children)
            if child not in reached and is_viable(child)
        ]

    def choose(options: list[AttackGraphNode]) -> AttackGraphNode:
        if weighting == Weighting.UNIFORM:
            return rng.choice(options)
        if weighting == Weighting.TTC:
            assert ttc_values is not None, 'Weighting.TTC needs ttc_values'
            weights = [1 / max(ttc_values[o], 1.0) for o in options]
            return rng.choices(options, weights=weights)[0]
        raise ValueError(f'Unknown weighting: {weighting}')

    # The last step performed, which the attack continues from
    last: AttackGraphNode | None = None
    while True:
        options = children_left(last) if last is not None else []
        if last is None or not options:
            starts_left = [n for n in starts if children_left(n)]
            if not starts_left:
                return None
            last = rng.choice(starts_left)
            options = children_left(last)

        step = choose(options)
        attacked_from[step] = last
        reached.add(step)
        if step == goal:
            break
        last = step

    path = [goal]
    while path[-1] in attacked_from:
        path.append(attacked_from[path[-1]])
    path.pop()  # the start node
    path.reverse()
    return path
