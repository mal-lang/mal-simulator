"""Tests of the attackers that plan a path through the attack graph and act
it out in the simulator: `PathFinderAttacker` and `WeightedPathAttacker`.

Both attackers run in the simulator and are tested only through the
actions they take.
"""

from collections.abc import Callable
from dataclasses import replace

import pytest
from maltoolbox.attackgraph import AttackGraph, AttackGraphNode
from maltoolbox.language import LanguageGraph
from maltoolbox.model import Model

from malsim import MalSimulator, Scenario, MalSimulatorSettings
from malsim.config.agent_settings import AttackerSettings, DefenderSettings
from malsim.config.node_property_rule import NodePropertyRule
from malsim.config.sim_settings import AttackSurfaceSettings
from malsim.mal_simulator import TTCMode, AttackerState
from malsim.policies import PathFinderAttacker, WeightedPathAttacker
from malsim.policies.decision_agent import DecisionAgent

AttackerFactory = Callable[[], DecisionAgent]

PATH_ATTACKERS = [
    pytest.param(lambda: PathFinderAttacker({}), id='path_finder'),
    pytest.param(lambda: WeightedPathAttacker({'seed': 100}), id='weighted_path'),
]


# Helpers


def _host_graph(lang_file: str) -> AttackGraph:
    """Attack graph of a test language with a single `Host` asset"""
    lang_graph = LanguageGraph.load_from_file(f'tests/testdata/langs/{lang_file}')
    model = Model('host_model', lang_graph)
    model.add_asset('Host', 'Host')
    return AttackGraph(lang_graph, model)


def _sim(
    attack_graph: AttackGraph,
    entry_point: str,
    goals: list[str],
    with_defender: bool = False,
    ttc_overrides: dict[str, str] | None = None,
) -> MalSimulator:
    """Simulator with expected-value TTCs and an attacker named `Attacker`"""
    agents: tuple[AttackerSettings[AttackGraphNode | str] | DefenderSettings, ...] = (
        AttackerSettings(
            name='Attacker',
            entry_points={attack_graph.get_node_by_full_name(entry_point)},
            goals=frozenset(attack_graph.get_node_by_full_name(g) for g in goals),
            ttc_dists=NodePropertyRule.from_optional_dict(
                {'by_asset_name': {'Host': ttc_overrides}} if ttc_overrides else None
            ),
        ),
    )
    if with_defender:
        agents += (DefenderSettings(name='Defender'),)
    return MalSimulator(
        attack_graph,
        sim_settings=MalSimulatorSettings(
            seed=100,
            ttc_mode=TTCMode.EXPECTED_VALUE,
            attack_surface=AttackSurfaceSettings(skip_unnecessary=False),
        ),
        agents=agents,
    )


def _path_validation_sim(*goals: str) -> MalSimulator:
    return _sim(_host_graph('path_validation_lang.mal'), 'Host:start', list(goals))


def _path_finding_sim(
    ttc_overrides: dict[str, str] | None = None, with_defender: bool = False
) -> MalSimulator:
    return _sim(
        _host_graph('path_finding_lang.mal'),
        'Host:start',
        ['Host:goal'],
        with_defender=with_defender,
        ttc_overrides=ttc_overrides,
    )


def _attacker_state(sim: MalSimulator) -> AttackerState:
    state = sim.agent_states['Attacker']
    assert isinstance(state, AttackerState)
    return state


def _run(
    sim: MalSimulator, agent: DecisionAgent, max_iter: int = 1000
) -> AttackerState:
    """Let `agent` act as the attacker until the simulation ends or the
    agent has no action, checking every action is in its action surface"""
    state = _attacker_state(sim)
    while not sim.done() and state.iteration < max_iter:
        node = agent.get_next_action(state)
        if node is None:
            break
        assert node in state.action_surface
        new_state = sim.step({'Attacker': [node]})['Attacker']
        assert isinstance(new_state, AttackerState)
        state = new_state
    return state


def _performed_in_order(state: AttackerState) -> list[str]:
    """Names of the steps the attacker performed, entry points excluded,
    in the order they were performed"""
    return [
        node.name
        for iteration in sorted(state.performed_nodes_order)
        for node in sorted(state.performed_nodes_order[iteration], key=lambda n: n.id)
        if node not in state.entry_points
    ]


@pytest.mark.parametrize('make_attacker', PATH_ATTACKERS)
@pytest.mark.parametrize('with_defender', [False, True], ids=['alone', 'defender'])
def test_reaches_goal_in_ttc_lang_scenario(
    make_attacker: AttackerFactory, with_defender: bool
) -> None:
    scenario = Scenario.load_from_file('tests/testdata/scenarios/ttc_lang_scenario.yml')
    sim = _sim(
        scenario.attack_graph,
        'Net1:easyAccess',
        ['DataD:read'],
        with_defender=with_defender,
    )

    state = _run(sim, make_attacker())

    goal = sim.sim_state.attack_graph.get_node_by_full_name('DataD:read')
    assert goal in state.performed_nodes


@pytest.mark.parametrize('make_attacker', PATH_ATTACKERS)
def test_performs_and_step_after_its_parents(make_attacker: AttackerFactory) -> None:
    """The attacker reaches both parents of the AND-step `joint` before it
    performs `joint`, then `goal`, and performs no other steps"""
    sim = _path_validation_sim('Host:goal')

    performed = _performed_in_order(_run(sim, make_attacker(), max_iter=100))

    assert set(performed) == {'shortcut', 'prereq1', 'prereq2', 'joint', 'goal'}
    assert len(performed) == len(set(performed))
    assert performed.index('prereq1') < performed.index('prereq2')
    assert performed.index('prereq2') < performed.index('joint')
    assert performed.index('shortcut') < performed.index('joint')
    assert performed[-1] == 'goal'


@pytest.mark.parametrize('make_attacker', PATH_ATTACKERS)
def test_no_action_when_and_step_parent_unreachable(
    make_attacker: AttackerFactory,
) -> None:
    """`lockedGoal` is reached only through an AND-step whose other parent
    can not be reached"""
    sim = _path_validation_sim('Host:lockedGoal')

    assert make_attacker().get_next_action(_attacker_state(sim)) is None


@pytest.mark.parametrize('make_attacker', PATH_ATTACKERS)
def test_no_action_once_goal_reached(make_attacker: AttackerFactory) -> None:
    sim = _path_validation_sim('Host:goal')
    agent = make_attacker()

    state = _run(sim, agent, max_iter=100)

    assert sim.sim_state.attack_graph.get_node_by_full_name('Host:goal') in (
        state.performed_nodes
    )
    assert agent.get_next_action(state) is None


@pytest.mark.parametrize('make_attacker', PATH_ATTACKERS)
@pytest.mark.parametrize(
    'ttc_overrides, expected',
    [
        pytest.param({}, ['shortcut', 'goal'], id='fewer_steps_wins_on_equal_ttc'),
        pytest.param(
            {'shortcut': 'HardAndCertain'},
            ['long1', 'long2', 'long3', 'goal'],
            id='low_ttc_beats_few_steps',
        ),
        pytest.param(
            {
                'shortcut': 'HardAndCertain',
                'long1': 'HardAndCertain',
                'long2': 'HardAndCertain',
                'long3': 'HardAndCertain',
            },
            ['shortcut', 'goal'],
            id='fewer_slow_steps_wins',
        ),
        pytest.param(
            {
                'shortcut': 'VeryHardAndCertain',
                'long1': 'HardAndCertain',
                'long2': 'HardAndCertain',
                'long3': 'HardAndCertain',
            },
            ['long1', 'long2', 'long3', 'goal'],
            id='ttc_outweighs_step_count',
        ),
    ],
)
def test_acts_out_cheapest_path(
    make_attacker: AttackerFactory,
    ttc_overrides: dict[str, str],
    expected: list[str],
) -> None:
    """The attacker performs the steps of the route with the lowest total
    TTC, in order. Steps without a TTC override have expected TTC 1,
    HardAndCertain 10 and VeryHardAndCertain 100."""
    sim = _path_finding_sim(ttc_overrides)

    state = _run(sim, make_attacker())

    assert _performed_in_order(state) == expected


@pytest.mark.parametrize('make_attacker', PATH_ATTACKERS)
def test_replans_when_defense_blocks_planned_path(
    make_attacker: AttackerFactory,
) -> None:
    """The attacker plans the short route, the defender blocks it before
    the attacker acts, and the attacker takes the long route instead"""
    sim = _path_finding_sim(with_defender=True)
    graph = sim.sim_state.attack_graph
    agent = make_attacker()
    state = _attacker_state(sim)
    assert agent.get_next_action(state) == graph.get_node_by_full_name('Host:shortcut')

    sim.step(
        {
            'Defender': [graph.get_node_by_full_name('Host:blockShortcut')],
            'Attacker': [],
        }
    )
    state = _run(sim, agent)

    assert _performed_in_order(state) == ['long1', 'long2', 'long3', 'goal']


# Goal selection


@pytest.mark.parametrize('make_attacker', PATH_ATTACKERS)
@pytest.mark.parametrize(
    'other_goals, expected',
    [
        pytest.param(['Host:long3'], ['long1', 'long2', 'long3'], id='other_goal'),
        pytest.param([], [], id='no_other_goal'),
    ],
)
def test_abandons_goal_that_becomes_unreachable(
    make_attacker: AttackerFactory, other_goals: list[str], expected: list[str]
) -> None:
    """The defender blocks the goal the attacker is heading for. The attacker
    takes the other goal, if any, and does not return to the blocked one even
    if it can be reached again, until the simulator is reset."""
    sim = _sim(
        _host_graph('path_finding_lang.mal'),
        'Host:start',
        ['Host:shortcut', *other_goals],
        with_defender=True,
    )
    graph = sim.sim_state.attack_graph
    shortcut = graph.get_node_by_full_name('Host:shortcut')
    agent = make_attacker()
    unblocked_state = _attacker_state(sim)
    assert agent.get_next_action(unblocked_state) == shortcut

    sim.step(
        {
            'Defender': [graph.get_node_by_full_name('Host:blockShortcut')],
            'Attacker': [],
        }
    )
    state = _run(sim, agent)

    assert _performed_in_order(state) == expected
    assert agent.get_next_action(state) is None

    reopened_state = replace(unblocked_state, iteration=state.iteration)
    assert make_attacker().get_next_action(reopened_state) == shortcut
    assert agent.get_next_action(reopened_state) != shortcut

    sim.reset()
    assert 'shortcut' in _performed_in_order(_run(sim, agent))


@pytest.mark.parametrize('make_attacker', PATH_ATTACKERS)
def test_picks_goal_anew_after_reset(make_attacker: AttackerFactory) -> None:
    """An attacker heading for `long3` when the simulator is reset does not
    keep that goal. The choice may be random, so several episodes are run."""
    sim = _sim(
        _host_graph('path_finding_lang.mal'),
        'Host:start',
        ['Host:shortcut', 'Host:long3'],
        with_defender=True,
    )
    graph = sim.sim_state.attack_graph
    agent = make_attacker()
    sim.step(
        {
            'Defender': [graph.get_node_by_full_name('Host:blockShortcut')],
            'Attacker': [],
        }
    )
    first_action = agent.get_next_action(_attacker_state(sim))
    assert first_action == graph.get_node_by_full_name('Host:long1')

    first_actions = set()
    for _ in range(20):
        sim.reset()
        action = agent.get_next_action(_attacker_state(sim))
        assert action is not None
        first_actions.add(action.name)
        sim.step({'Attacker': [action]})
        agent.get_next_action(_attacker_state(sim))

    assert 'shortcut' in first_actions


# WeightedPathAttacker settings


@pytest.mark.parametrize(
    'step_weight, expected',
    [
        pytest.param(0.0, ['long1', 'long2', 'long3', 'goal'], id='no_step_weight'),
        pytest.param(3.0, ['long1', 'long2', 'long3', 'goal'], id='small_step_weight'),
        pytest.param(4.0, ['shortcut', 'goal'], id='large_step_weight'),
    ],
)
def test_step_weight_trades_ttc_for_fewer_steps(
    step_weight: float, expected: list[str]
) -> None:
    """The planned path has the lowest sum(ttc + step_weight) over its
    steps. With `shortcut` at TTC 10 the short route costs 11 + 2w and
    the long route 4 + 4w, so the short route wins for w > 3.5."""
    sim = _path_finding_sim({'shortcut': 'HardAndCertain'})
    agent = WeightedPathAttacker({'seed': 100, 'step_weight': step_weight})

    state = _run(sim, agent)

    assert _performed_in_order(state) == expected
