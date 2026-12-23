"""
Validation of AND-steps in generated attack paths

From the paper "Informed Defense: How Attacker Profiles Transform
Vulnerability Assessments" (Naseer, Fodor and Ekstedt, IEEE CSR 2025),
https://doi.org/10.1109/CSR64739.2025.11130094

Generated paths treat AND-steps as OR-steps. The generated paths that
reach the target are potentially successful paths (PSPs). A PSP together
with the PSPs that reach the other parents of its AND-steps forms truly
successful paths (TSPs).

Note: Experimental, not proven correct
"""

from __future__ import annotations
from collections.abc import Set
from typing import TYPE_CHECKING

from maltoolbox.attackgraph import AttackGraphNode

from malsim.policies.utils.helpers import required_parents

if TYPE_CHECKING:
    from malsim.mal_simulator.simulator_state import MalSimulatorState


def _and_nodes(path: list[AttackGraphNode]) -> list[AttackGraphNode]:
    """Return the AND-steps in path"""
    return [node for node in path if node.type == 'and']


def get_path_through_node(
    node: AttackGraphNode,
    potential_successful_paths: list[list[AttackGraphNode]],
) -> list[AttackGraphNode] | None:
    """Return the first potentially successful path that goes through node,
    None if there is none"""
    return next((path for path in potential_successful_paths if node in path), None)


def validate_and_nodes_recursively(
    path: list[AttackGraphNode],
    potential_successful_paths: list[list[AttackGraphNode]],
    sim_state: MalSimulatorState,
    performed_nodes: Set[AttackGraphNode],
    validating_and_nodes: set[AttackGraphNode],
    failed_and_nodes: set[AttackGraphNode],
    validated_and_nodes: set[AttackGraphNode],
    truly_successful_paths: list[list[AttackGraphNode]],
) -> bool:
    """Algorithm 1 `validate_and_nodes_recursively` from the paper
    "Informed Defense: How Attacker Profiles Transform Vulnerability
    Assessments", https://doi.org/10.1109/CSR64739.2025.11130094

    Check that all parents of the AND-steps in path are performed or
    reached by potentially successful paths (PSPs), and recursively that
    the AND-steps in those paths are valid. A valid path and its supporting
    paths are added to `truly_successful_paths` and removed from
    `potential_successful_paths`. A path to a parent without AND-steps is
    not a supporting path.

    Args:
    path                       - a candidate path
    potential_successful_paths - PSPs to take paths to parents from
    sim_state                  - the simulator state
    performed_nodes            - steps the attacker has already performed
    validating_and_nodes       - AND-steps under validation
    failed_and_nodes           - AND-steps that failed validation
    validated_and_nodes        - AND-steps that passed validation
    truly_successful_paths     - validated paths are added here

    Returns: True if the path is valid, False otherwise
    """
    and_nodes_in_path = _and_nodes(path)
    if not and_nodes_in_path:
        truly_successful_paths.append(path)
        return True

    supporting_paths: list[list[AttackGraphNode]] = []
    for and_node in and_nodes_in_path:
        if and_node in failed_and_nodes:
            return False
        if and_node in validated_and_nodes:
            continue
        if and_node in validating_and_nodes:
            continue

        validating_and_nodes.add(and_node)
        for parent in required_parents(sim_state, and_node):
            if parent in performed_nodes:
                continue

            path_through_parent = get_path_through_node(
                parent, potential_successful_paths
            )
            if path_through_parent is None:
                failed_and_nodes.add(and_node)
                return False

            if not _and_nodes(path_through_parent):
                continue
            if not validate_and_nodes_recursively(
                path_through_parent,
                potential_successful_paths,
                sim_state,
                performed_nodes,
                validating_and_nodes,
                failed_and_nodes,
                validated_and_nodes,
                truly_successful_paths,
            ):
                return False
            supporting_paths.append(path_through_parent)

        validated_and_nodes.add(and_node)

    truly_successful_paths.append(path)
    truly_successful_paths.extend(supporting_paths)
    # Remove by identity, equal paths generated separately stay
    potential_successful_paths[:] = [
        p
        for p in potential_successful_paths
        if p is not path and all(p is not s for s in supporting_paths)
    ]
    return True


def validate_attack_paths(
    potential_successful_paths: list[list[AttackGraphNode]],
    sim_state: MalSimulatorState,
    reached_nodes: Set[AttackGraphNode],
) -> list[list[AttackGraphNode]]:
    """Return the potentially successful paths that are feasible

    A path is feasible if the parents of all its AND-steps can be reached,
    given the simulator state and the performed steps. Each returned path
    includes the steps needed to reach those parents.

    Args:
    potential_successful_paths - paths that reach the target when
                                 AND-steps are treated as OR-steps
    sim_state                  - the simulator state
    reached_nodes              - steps the attacker has already reached in the
                                 current state

    Returns: the steps to perform for each currently legal attack path, without
    duplicates or performed steps.
    """
    pool = list(potential_successful_paths)
    ret_paths: list[list[AttackGraphNode]] = []
    for path in potential_successful_paths:
        if not any(p is path for p in pool):
            continue  # used as a supporting path by an earlier plan
        truly_successful_paths: list[list[AttackGraphNode]] = []
        if not validate_and_nodes_recursively(
            path,
            pool,
            sim_state,
            reached_nodes,
            set(),
            set(),
            set(),
            truly_successful_paths,
        ):
            continue

        plan_paths = [path]
        reached = set(reached_nodes)
        for plan_path in plan_paths:
            for and_node in _and_nodes(plan_path):
                for parent in required_parents(sim_state, and_node):
                    if parent in reached:
                        continue
                    reached.add(parent)
                    path_through_parent = get_path_through_node(
                        parent, truly_successful_paths + pool
                    )
                    if path_through_parent is not None:
                        end = path_through_parent.index(parent) + 1
                        plan_paths.append(path_through_parent[:end])

        ret_paths.append(
            list(
                dict.fromkeys(
                    step
                    for plan_path in reversed(plan_paths)
                    for step in plan_path
                    if step not in reached_nodes
                )
            )
        )
    return ret_paths
