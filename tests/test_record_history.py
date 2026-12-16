"""`MalSimulatorSettings.record_history`: with it off the native simulator
keeps no episode history. The simulation itself must not change, the
native reads that are rebuilt from the history must raise, and the
setting must load from a scenario file."""

from pathlib import Path
from typing import Any

import pytest

from malsim import _native
from malsim.config.sim_settings import MalSimulatorSettings
from malsim.dyna_mal_simulator.simulator import DynaMalSimulator
from malsim.dyna_mal_simulator.simulator_state import AssetOp, AssocOp
from malsim.mal_simulator.simulator import MalSimulator
from malsim.scenario.scenario import Scenario

from .test_scenario import path_relative_to_tests

WIPER = './testdata/scenarios/wiper_scenario.yml'
DYNA_SCENARIOS = [
    WIPER,
    './testdata/scenarios/dynamic_stress_scenario.yml',
    './testdata/scenarios/actions_effects_scenario.yml',
    './testdata/scenarios/dyna_defense_scenario.yml',
]
STATIC_SCENARIOS = [
    './testdata/scenarios/traininglang_scenario.yml',
    './testdata/scenarios/traininglang_observability_scenario.yml',
]


def test_default_is_on() -> None:
    assert MalSimulatorSettings().record_history is True


def test_scenario_file_sets_record_history(tmp_path: Path) -> None:
    source = Path(path_relative_to_tests(WIPER))
    text = source.read_text().replace(
        'sim_settings:\n', 'sim_settings:\n  record_history: false\n'
    )
    for relative in ('../langs/', '../models/'):
        text = text.replace(relative, f'{source.parent}/{relative}')
    path = tmp_path / 'scenario.yml'
    path.write_text(text)
    assert Scenario.load_from_file(str(path)).sim_settings.record_history is False


def _wiper_native(record_history: bool) -> tuple[Any, dict[str, Any]]:
    scenario = Scenario.load_from_file(path_relative_to_tests(WIPER))
    infect = scenario.attack_graph.get_node_by_full_name('InfectedDevice:infect')
    assert infect is not None
    sim = _native.DynaSimulator(scenario.attack_graph, scenario.model)
    sim.reset_native(
        {
            'compromise_entrypoints_at_start': False,
            'record_history': record_history,
        },
        {'WiperController': {'type': 'attacker', 'entry_points': [infect.id]}},
        42,
    )
    step_out = sim.step_native({'WiperController': [infect.id]})
    return sim, step_out


def test_native_reads_raise_without_history() -> None:
    sim, step_out = _wiper_native(record_history=False)
    # The step's own output does not depend on the history.
    assert step_out['sim_state']['step_modification_record']
    assert sim.terminated_native() == {'WiperController': False}
    episode = sim.episode_native()
    for read in (
        sim.agent_states_native,
        sim.sim_state_native,
        sim.recording_native,
        lambda: episode.snapshot_native(0),
        lambda: episode.snapshot_native(1),
    ):
        with pytest.raises(ValueError, match='record_history'):
            read()


def test_native_reads_work_with_history() -> None:
    sim, step_out = _wiper_native(record_history=True)
    assert sim.agent_states_native()['iteration'] == 1
    assert len(sim.sim_state_native()['modification_record']) == len(
        step_out['sim_state']['step_modification_record']
    )
    assert set(sim.recording_native()) == {1}
    assert sim.episode_native().snapshot_native(0)['iteration'] == 0


def _op_key(op: AssetOp | AssocOp) -> tuple[Any, ...]:
    if isinstance(op, AssetOp):
        return ('asset', op.type.name, op.asset.id, op.asset.name)
    left, field, right = op.assoc
    return ('assoc', op.type.name, left.id, left.name, field, right.id, right.name)


def _states_key(states: dict[str, Any]) -> dict[str, Any]:
    # By node id: a node a model effect removed stays in `performed_nodes`,
    # and its `full_name` can no longer be read.
    return {
        name: (
            sorted(n.id for n in s.performed_nodes),
            sorted(n.id for n in s.action_surface),
            sorted(n.id for n in s.step_performed_nodes),
            s.iteration,
        )
        for name, s in states.items()
    }


def _recording_key(recording: Any) -> dict[Any, Any]:
    return {
        it: {name: [n.id for n in nodes] for name, nodes in per.items()}
        for it, per in recording.items()
    }


def _play(
    sim_class: type[MalSimulator],
    file: str,
    record_history: bool,
    seed: int,
    steps: int,
) -> list[Any]:
    """Plays `file` with deterministic actions (each agent's first
    action-surface node by full name), returning a trace of everything
    observable after reset and after every step."""
    scenario = Scenario.load_from_file(path_relative_to_tests(file))
    settings = scenario.sim_settings
    settings.record_history = record_history
    settings.seed = seed
    sim = sim_class.from_scenario(scenario, sim_settings=settings)
    states = sim.reset()
    trace: list[Any] = [_states_key(states)]
    for _ in range(steps):
        if sim.done():
            break
        actions = {
            name: sorted(s.action_surface, key=lambda n: n.full_name)[:1]
            for name, s in states.items()
        }
        states = sim.step(actions)
        trace.append(_states_key(states))
        trace.append(_recording_key(sim.recording))
        record = getattr(sim.sim_state, 'modification_record', [])
        trace.append([_op_key(op) for op in record])
    return trace


@pytest.mark.parametrize('file', DYNA_SCENARIOS)
def test_dyna_simulation_is_unchanged(file: str) -> None:
    for seed in range(3):
        with_history = _play(DynaMalSimulator, file, True, seed, 40)
        without = _play(DynaMalSimulator, file, False, seed, 40)
        assert with_history == without


def test_dyna_trace_covers_model_effects() -> None:
    """The comparison above proves something only if model effects ran."""
    trace = _play(DynaMalSimulator, DYNA_SCENARIOS[1], False, 0, 40)
    assert trace[-1], 'no model modification happened'


@pytest.mark.parametrize('file', STATIC_SCENARIOS)
def test_static_simulation_is_unchanged(file: str) -> None:
    for seed in range(3):
        with_history = _play(MalSimulator, file, True, seed, 40)
        without = _play(MalSimulator, file, False, seed, 40)
        assert with_history == without
