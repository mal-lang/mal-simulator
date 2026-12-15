//! `update_attack_surface` must always give exactly what a full
//! `get_attack_surface` rebuild gives. Two sweeps check that:
//!
//! - `simulated_surfaces_match_full_rebuild`: every test scenario, under
//!   many combinations of settings and seeds, played by random attackers
//!   and defenders on the plain and dyna simulators. Every attacker's
//!   surface is compared with a full rebuild after every step.
//! - `random_updates_match_full_rebuild`: `update_attack_surface` called
//!   directly on real graphs with random performed nodes and defenses -
//!   also ones no attacker could reach - and random actionability,
//!   necessity and impossible steps; between updates, necessity and edges
//!   are also changed at random, as a model effect can, and re-checked via
//!   `update_attack_surface_rechecking`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use malsim_core::attack_surface::{
    get_attack_surface, update_attack_surface, update_attack_surface_rechecking,
};
use malsim_core::dyna_attacker_step::DynaAttackerStepError;
use malsim_core::dyna_defender_step::DynaDefenderStepError;
use malsim_core::dyna_simulator::DynaSimulator;
use malsim_core::graph_state::{compute_initial_graph_state, TtcMode};
use malsim_core::graph_utils::sort_by_node_id;
use malsim_core::model_effects::{AssetOp, AssocOp, ModEffectOp};
use malsim_core::scenario::Scenario;
use malsim_core::settings::{FlatAgentSettings, FlatDefenderSettings, MalSimulatorSettings};
use malsim_core::simulator::{SimState, Simulator, SimulatorError, StepOutcome};
use malsim_core::types::{NodeDenseMap, NodeSet};
use maltoolbox_attackgraph::{AttackGraph, AttackGraphNodeId};
use maltoolbox_language::graph::attack_step::AttackStepType;
use rand::rngs::StdRng;
use rand::seq::{IndexedRandom, SliceRandom};
use rand::{RngExt, SeedableRng};

/// Coverage counters for the simulated sweeps, so a pass can't hide a
/// sweep that never hit the interesting cases. Each test keeps its own
/// (tests run in parallel), and `run_case` adds to it.
#[derive(Default, Debug)]
struct Coverage {
    episodes: usize,
    reset_failures: usize,
    steps: usize,
    steps_with_new_defenses: usize,
    steps_with_surface_removals: usize,
    steps_with_model_effects: usize,
    // Model-effect steps, which the surface update follows incrementally
    // by re-checking the nodes they relinked: the cases where it could go
    // wrong.
    model_effect_steps_removing_assets: usize,
    model_effect_steps_removing_assocs: usize,
    model_effect_steps_changing_necessity: usize,
    model_effect_steps_with_surface_additions: usize,
    model_effect_steps_with_surface_removals: usize,
    // Several agents changing the graph within one step.
    steps_with_defender_model_effects: usize,
    steps_with_defender_and_attacker_model_effects: usize,
    steps_with_several_attackers_model_effects: usize,
    // A node an attacker had performed was removed.
    steps_removing_performed_nodes: usize,
    // An exist/notExist node gained or lost a child.
    steps_relinking_existence_steps: usize,
    // An attacker's surface changed in a step where it performed nothing.
    steps_changing_idle_attackers_surface: usize,
    // One agent performed or enabled several nodes with model effects.
    steps_with_several_effects_by_one_agent: usize,
    // Steps the simulator rejected (see `Driver::step`); each ends its
    // episode.
    rejected_steps: usize,
}

/// Coverage counters for `random_updates_match_full_rebuild`: rounds that
/// changed necessity or edges (re-checked through
/// `update_attack_surface_rechecking`), and those where that changed the
/// surface.
static ROUNDS_CHANGING_NECESSITY: AtomicUsize = AtomicUsize::new(0);
static ROUNDS_CHANGING_EDGES: AtomicUsize = AtomicUsize::new(0);
static RECHECK_ROUNDS_WITH_SURFACE_CHANGES: AtomicUsize = AtomicUsize::new(0);

fn bump(counter: &AtomicUsize) {
    counter.fetch_add(1, Ordering::Relaxed);
}

fn scenario_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/testdata/scenarios")
}

fn scenario_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            scenario_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "yml" || e == "yaml") {
            out.push(path);
        }
    }
}

/// Every test scenario that loads offline (some need the network or are
/// deliberately broken), with whether it is a dyna-MAL scenario.
fn scenarios() -> Vec<(PathBuf, bool)> {
    let mut files = Vec::new();
    scenario_files(&scenario_dir(), &mut files);
    let loaded: Vec<(PathBuf, bool)> = files
        .into_iter()
        .filter(|path| !path.to_string_lossy().contains("git_url"))
        .filter(|path| Scenario::load_from_file(path).is_ok())
        .map(|path| {
            let name = path.to_string_lossy();
            let dyna = name.contains("dynamal") || name.contains("dynamic_");
            (path, dyna)
        })
        .collect();
    loaded
}

fn sorted(
    graph: &AttackGraph,
    ids: impl IntoIterator<Item = AttackGraphNodeId>,
) -> Vec<AttackGraphNodeId> {
    let mut ids: Vec<AttackGraphNodeId> = ids.into_iter().collect();
    sort_by_node_id(graph, &mut ids);
    ids
}

/// Asserts every attacker's surface equals a full rebuild.
fn check_surfaces(graph: &AttackGraph, state: &SimState, label: &str, step: u64) {
    for (name, runtime) in &state.attackers {
        let mut expected = get_attack_surface(
            graph,
            state.settings.attack_surface.skip_compromised,
            state.settings.attack_surface.skip_unnecessary,
            runtime.actionable_steps.as_ref(),
            &runtime.performed_nodes,
            None,
            &state.graph_state.impossible_attack_steps,
            &state.enabled_defenses,
            &state.graph_state.necessity_per_node,
        )
        .unwrap();
        if runtime.iteration == 0 && !state.settings.compromise_entrypoints_at_start {
            expected.extend(runtime.entry_points.iter().copied());
        }
        assert_eq!(
            runtime.action_surface, expected,
            "{label}: attacker {name} at step {step}"
        );
    }
}

enum Driver {
    Static(Simulator),
    Dyna(DynaSimulator),
}

impl Driver {
    fn state(&self) -> &SimState {
        match self {
            Driver::Static(s) => s.state().unwrap(),
            Driver::Dyna(s) => s.state().unwrap(),
        }
    }

    /// Steps; returns the step's outcome and model modifications, or
    /// `None` if the simulator rejected the step because an earlier agent's
    /// model effect removed a node a later agent chose (the state is not
    /// usable after that).
    fn step(
        &mut self,
        actions: &HashMap<String, Vec<AttackGraphNodeId>>,
    ) -> Option<(StepOutcome, Vec<ModEffectOp>)> {
        match self {
            Driver::Static(s) => Some((s.step(actions).unwrap(), Vec::new())),
            Driver::Dyna(s) => match s.step(actions) {
                Ok(outcome) => Some((outcome.step, outcome.step_modification_record)),
                Err(SimulatorError::DynaAttackerStep(DynaAttackerStepError::NodeNotInGraph(_)))
                | Err(SimulatorError::DynaDefenderStep(DynaDefenderStepError::NodeNotInGraph(_))) => {
                    None
                }
                Err(e) => panic!("step failed: {e:?}"),
            },
        }
    }
}

fn has_model_effects(graph: &AttackGraph, node_id: AttackGraphNodeId) -> bool {
    let node = &graph.nodes[node_id];
    node.additive_model_effects
        .as_ref()
        .is_some_and(|e| !e.is_empty())
        || node
            .subtractive_model_effects
            .as_ref()
            .is_some_and(|e| !e.is_empty())
}

/// With `prefer_effects`, half the time picks one or (a third of the time)
/// two nodes with model effects from `surface` (if it has any); otherwise
/// returns `None`. Two nodes make one agent run several model effects, and
/// so several graph regenerations, within one step.
fn effect_nodes(
    graph: &AttackGraph,
    surface: &[AttackGraphNodeId],
    rng: &mut StdRng,
    prefer_effects: bool,
) -> Option<Vec<AttackGraphNodeId>> {
    if !prefer_effects || rng.random::<f64>() < 0.5 {
        return None;
    }
    let with_effects: Vec<AttackGraphNodeId> = surface
        .iter()
        .copied()
        .filter(|&n| has_model_effects(graph, n))
        .collect();
    let count = if rng.random::<f64>() < 1.0 / 3.0 {
        2
    } else {
        1
    };
    let chosen: Vec<AttackGraphNodeId> = with_effects.sample(rng, count).copied().collect();
    (!chosen.is_empty()).then_some(chosen)
}

/// Random actions: attackers mostly pick from their surface (one or
/// several nodes), sometimes an arbitrary node or nothing; defenders
/// sometimes enable one or more defenses from their surface. On dyna
/// runs every agent picks at most one node: a model effect of one chosen
/// node can delete another, which the simulator rejects. With
/// `prefer_effects`, agents often pick nodes with model effects.
fn random_actions(
    graph: &AttackGraph,
    state: &SimState,
    rng: &mut StdRng,
    dyna: bool,
    prefer_effects: bool,
) -> HashMap<String, Vec<AttackGraphNodeId>> {
    let all_nodes = sorted(graph, graph.nodes.keys());
    let mut actions = HashMap::new();
    for (name, runtime) in &state.attackers {
        let surface = sorted(graph, runtime.action_surface.iter().copied());
        let mut chosen = Vec::new();
        if let Some(nodes) = effect_nodes(graph, &surface, rng, prefer_effects) {
            actions.insert(name.clone(), nodes);
            continue;
        }
        let roll: f64 = rng.random();
        if roll < 0.75 {
            let count = if !dyna && rng.random::<f64>() < 0.2 {
                3
            } else {
                1
            };
            chosen.extend(surface.sample(rng, count).copied());
        } else if roll < 0.9 {
            chosen.extend(all_nodes.choose(rng).copied());
        }
        actions.insert(name.clone(), chosen);
    }
    for (name, runtime) in &state.defenders {
        let surface = sorted(graph, runtime.action_surface.iter().copied());
        let mut chosen = Vec::new();
        if let Some(nodes) = effect_nodes(graph, &surface, rng, prefer_effects) {
            actions.insert(name.clone(), nodes);
            continue;
        }
        let roll: f64 = rng.random();
        if roll < 0.25 {
            chosen.extend(surface.choose(rng).copied());
        } else if roll < 0.3 && !dyna {
            chosen.extend(surface.sample(rng, 3).copied());
        }
        actions.insert(name.clone(), chosen);
    }
    actions
}

/// The (exist/notExist node, child) edges of the live graph.
fn existence_edges(graph: &AttackGraph) -> NodeSet2 {
    graph
        .nodes
        .iter()
        .filter(|(_, n)| {
            matches!(
                n.step_type,
                AttackStepType::Exist | AttackStepType::NotExist
            )
        })
        .flat_map(|(id, n)| n.children.iter().map(move |&c| (id, c)))
        .collect()
}

type NodeSet2 = std::collections::HashSet<(AttackGraphNodeId, AttackGraphNodeId)>;

#[allow(clippy::too_many_arguments)]
fn run_case(
    cov: &mut Coverage,
    path: &Path,
    dyna: bool,
    settings: MalSimulatorSettings,
    seed: u64,
    steps: u64,
    prefer_effects: bool,
) {
    let label = format!(
        "{} dyna={dyna} seed={seed} {settings:?}",
        path.file_name().unwrap().to_string_lossy()
    );
    let scenario = Scenario::load_from_file(path).unwrap();
    let mut driver = if dyna {
        let mut sim = DynaSimulator::new(scenario.attack_graph.clone(), scenario.model.clone());
        sim.restore_model().unwrap();
        Driver::Dyna(sim)
    } else {
        Driver::Static(Simulator::new(scenario.attack_graph.clone()))
    };
    let mut agents = scenario
        .flatten_agents(&mut StdRng::seed_from_u64(seed))
        .unwrap();
    // Without a defender no defense is ever enabled mid-episode.
    if !agents
        .iter()
        .any(|(_, a)| matches!(a, FlatAgentSettings::Defender(_)))
    {
        agents.push((
            "TestDefender".to_string(),
            FlatAgentSettings::Defender(FlatDefenderSettings {
                actionable_steps: None,
                observable_steps: None,
                false_positive_rates: None,
                false_negative_rates: None,
            }),
        ));
    }
    let reset = match &mut driver {
        Driver::Static(sim) => sim.reset(&settings, agents, seed).map(|_| ()),
        Driver::Dyna(sim) => sim.reset(&settings, agents, seed).map(|_| ()),
    };
    if reset.is_err() {
        // Some settings combinations are invalid for some scenarios.
        cov.reset_failures += 1;
        return;
    }
    cov.episodes += 1;

    let graph_rc = scenario.attack_graph.clone();
    check_surfaces(&graph_rc.borrow(), driver.state(), &label, 0);
    let mut rng = StdRng::seed_from_u64(seed ^ 0xa77ac);
    for step in 1..=steps {
        if driver.state().done() {
            break;
        }
        let actions = random_actions(
            &graph_rc.borrow(),
            driver.state(),
            &mut rng,
            dyna,
            prefer_effects,
        );
        // Which agents' actions can run model effects (read before the
        // step: it can remove the nodes).
        let effect_actions: HashMap<&String, bool> = actions
            .iter()
            .map(|(name, nodes)| {
                let graph = graph_rc.borrow();
                (
                    name,
                    nodes
                        .iter()
                        .any(|&n| graph.nodes.contains_key(n) && has_model_effects(&graph, n)),
                )
            })
            .collect();
        let existence_before = existence_edges(&graph_rc.borrow());
        let effect_nodes_before: NodeSet = {
            let graph = graph_rc.borrow();
            actions
                .values()
                .flatten()
                .copied()
                .filter(|&n| graph.nodes.contains_key(n) && has_model_effects(&graph, n))
                .collect()
        };
        let performed_before: NodeSet = driver
            .state()
            .attackers
            .values()
            .flat_map(|a| a.performed_nodes.iter().copied())
            .filter(|&n| graph_rc.borrow().nodes.contains_key(n))
            .collect();
        let defenses_before = driver.state().enabled_defenses.len();
        let surfaces_before: Vec<NodeSet> = driver
            .state()
            .attackers
            .values()
            .map(|a| a.action_surface.clone())
            .collect();
        let necessity_before = driver.state().graph_state.necessity_per_node.clone();
        let Some((outcome, ops)) = driver.step(&actions) else {
            cov.rejected_steps += 1;
            break;
        };
        cov.steps += 1;
        if !ops.is_empty() {
            cov.steps_with_model_effects += 1;
            if ops
                .iter()
                .any(|op| matches!(op, ModEffectOp::Asset(AssetOp::Removed { .. })))
            {
                cov.model_effect_steps_removing_assets += 1;
            }
            if ops
                .iter()
                .any(|op| matches!(op, ModEffectOp::Assoc(AssocOp::Removed { .. })))
            {
                cov.model_effect_steps_removing_assocs += 1;
            }
            let necessity = &driver.state().graph_state.necessity_per_node;
            if necessity_before
                .iter()
                .any(|(id, v)| necessity.contains_key(id) && necessity[id] != *v)
            {
                cov.model_effect_steps_changing_necessity += 1;
            }
            let mut attackers = driver.state().attackers.values().zip(&surfaces_before);
            if attackers
                .clone()
                .any(|(a, before)| a.action_surface.iter().any(|n| !before.contains(n)))
            {
                cov.model_effect_steps_with_surface_additions += 1;
            }
            if attackers.any(|(a, before)| before.iter().any(|n| !a.action_surface.contains(n))) {
                cov.model_effect_steps_with_surface_removals += 1;
            }

            // Which agents actually ran model effects: a defender that
            // enabled such a defense, an attacker that performed such a
            // step.
            let defender_effects = actions.iter().any(|(name, nodes)| {
                state_is_defender(driver.state(), name)
                    && effect_actions[name]
                    && nodes
                        .iter()
                        .any(|n| outcome.step_enabled_defenses.contains(n))
            });
            let attackers_with_effects = outcome
                .attackers
                .iter()
                .filter(|(name, o)| {
                    effect_actions.get(name).copied().unwrap_or(false)
                        && actions[*name]
                            .iter()
                            .any(|n| o.step_performed_nodes.contains(n))
                })
                .count();
            if defender_effects {
                cov.steps_with_defender_model_effects += 1;
                if attackers_with_effects > 0 {
                    cov.steps_with_defender_and_attacker_model_effects += 1;
                }
            }
            if attackers_with_effects > 1 {
                cov.steps_with_several_attackers_model_effects += 1;
            }
            let done_by = |name: &String, n: &AttackGraphNodeId| match outcome.attackers.get(name) {
                Some(o) => o.step_performed_nodes.contains(n),
                None => outcome.step_enabled_defenses.contains(n),
            };
            if actions.iter().any(|(name, nodes)| {
                nodes
                    .iter()
                    .filter(|&n| effect_nodes_before.contains(n) && done_by(name, n))
                    .count()
                    > 1
            }) {
                cov.steps_with_several_effects_by_one_agent += 1;
            }
            if performed_before
                .iter()
                .any(|&n| !graph_rc.borrow().nodes.contains_key(n))
            {
                cov.steps_removing_performed_nodes += 1;
            }
            if existence_edges(&graph_rc.borrow()) != existence_before {
                cov.steps_relinking_existence_steps += 1;
            }
            if driver
                .state()
                .attackers
                .iter()
                .zip(&surfaces_before)
                .any(|((name, a), before)| {
                    outcome.attackers[name].step_performed_nodes.is_empty()
                        && a.action_surface != *before
                })
            {
                cov.steps_changing_idle_attackers_surface += 1;
            }
        }
        if driver.state().enabled_defenses.len() > defenses_before {
            cov.steps_with_new_defenses += 1;
        }
        if driver
            .state()
            .attackers
            .values()
            .zip(&surfaces_before)
            .any(|(a, before)| before.iter().any(|n| !a.action_surface.contains(n)))
        {
            cov.steps_with_surface_removals += 1;
        }
        check_surfaces(&graph_rc.borrow(), driver.state(), &label, step);
    }
}

fn state_is_defender(state: &SimState, name: &str) -> bool {
    state.defenders.contains_key(name)
}

/// The 32 combinations of the settings the surface depends on.
fn settings_variants(base: MalSimulatorSettings) -> impl Iterator<Item = MalSimulatorSettings> {
    (0..32u32).map(move |bits| {
        let mut settings = base;
        settings.attack_surface.skip_compromised = bits & 1 != 0;
        settings.attack_surface.skip_unnecessary = bits & 2 != 0;
        settings.compromise_entrypoints_at_start = bits & 4 != 0;
        settings.ttc_mode = if bits & 8 != 0 {
            TtcMode::PerStepSample
        } else {
            TtcMode::Disabled
        };
        settings.run_defense_step_bernoullis = bits & 16 != 0;
        settings.run_attack_step_bernoullis = bits & 16 != 0;
        settings
    })
}

#[test]
fn simulated_surfaces_match_full_rebuild() {
    let scenarios = scenarios();
    let mut cov = Coverage::default();
    let mut cases = 0;
    for (path, dyna) in &scenarios {
        let base = Scenario::load_from_file(path).unwrap().sim_settings;
        for settings in settings_variants(base) {
            for seed in 0..3 {
                // Every scenario on the plain simulator; dyna scenarios
                // also on the dyna one.
                run_case(&mut cov, path, false, settings, seed, 100, false);
                if *dyna {
                    run_case(&mut cov, path, true, settings, seed, 100, false);
                }
                cases += 1;
            }
        }
    }
    eprintln!("{} scenarios, {cases} cases: {cov:#?}", scenarios.len());
    assert!(cov.steps_with_new_defenses > 1000);
    assert!(cov.steps_with_surface_removals > 1000);
    assert!(cov.steps_with_model_effects > 100);
    assert!(cov.model_effect_steps_removing_assets > 0);
    assert!(cov.model_effect_steps_removing_assocs > 0);
    // No test scenario's model effects change an existing node's
    // necessity; `random_updates_match_full_rebuild` covers that case.
    assert!(cov.model_effect_steps_with_surface_additions > 0);
    assert!(cov.model_effect_steps_with_surface_removals > 0);
}

/// `dynamic_stress_scenario.yml` (two attackers, two defenders, defenses
/// and attack steps with model effects, exist/notExist steps over changing
/// associations), with agents preferring steps with model effects: several
/// agents change the graph within one step, which the surface update has
/// to follow in one go.
#[test]
fn stress_scenario_surfaces_match_full_rebuild() {
    let path = scenario_dir().join("dynamic_stress_scenario.yml");
    let base = Scenario::load_from_file(&path).unwrap().sim_settings;
    let mut cov = Coverage::default();
    for settings in settings_variants(base) {
        for seed in 0..20 {
            run_case(&mut cov, &path, true, settings, seed, 200, true);
        }
    }
    eprintln!("stress scenario: {cov:#?}");
    assert_eq!(cov.reset_failures, 0);
    assert!(cov.rejected_steps < cov.episodes);
    assert!(cov.steps_with_model_effects > 10_000);
    assert!(cov.model_effect_steps_removing_assets > 1000);
    assert!(cov.model_effect_steps_removing_assocs > 1000);
    assert!(cov.model_effect_steps_with_surface_additions > 1000);
    assert!(cov.model_effect_steps_with_surface_removals > 1000);
    assert!(cov.steps_with_defender_model_effects > 1000);
    assert!(cov.steps_with_defender_and_attacker_model_effects > 500);
    assert!(cov.steps_with_several_attackers_model_effects > 500);
    assert!(cov.steps_removing_performed_nodes > 500);
    assert!(cov.steps_relinking_existence_steps > 1000);
    assert!(cov.steps_changing_idle_attackers_surface > 100);
    assert!(cov.steps_with_several_effects_by_one_agent > 500);
}

/// Random sets over the graph, built from node-id-sorted lists so the test
/// is reproducible.
fn random_subset(nodes: &[AttackGraphNodeId], p: f64, rng: &mut StdRng) -> NodeSet {
    nodes
        .iter()
        .copied()
        .filter(|_| rng.random::<f64>() < p)
        .collect()
}

fn random_update_case(path: &Path, seed: u64) {
    let label = format!(
        "{} seed={seed}",
        path.file_name().unwrap().to_string_lossy()
    );
    let scenario = Scenario::load_from_file(path).unwrap();
    let mut graph = scenario.attack_graph.borrow_mut();
    let mut rng = StdRng::seed_from_u64(seed);
    let nodes = sorted(&graph, graph.nodes.keys());
    if nodes.is_empty() {
        return;
    }
    let defenses: Vec<AttackGraphNodeId> = nodes
        .iter()
        .copied()
        .filter(|&n| graph.nodes[n].step_type == AttackStepType::Defense)
        .collect();

    let realistic = rng.random::<f64>() < 0.5;
    let (impossible, mut necessity): (NodeSet, NodeDenseMap<bool>) = if realistic {
        let graph_state =
            compute_initial_graph_state(&graph, TtcMode::Disabled, true, true, &mut rng).unwrap();
        (
            graph_state.impossible_attack_steps,
            graph_state.necessity_per_node,
        )
    } else {
        (
            random_subset(&nodes, 0.1, &mut rng),
            nodes
                .iter()
                .map(|&n| (n, rng.random::<f64>() < 0.8))
                .collect(),
        )
    };
    let actionable = (rng.random::<f64>() < 0.3).then(|| random_subset(&nodes, 0.7, &mut rng));
    let actionable = actionable.as_ref();

    for (skip_compromised, skip_unnecessary) in
        [(false, false), (true, false), (false, true), (true, true)]
    {
        let mut performed = random_subset(&nodes, 0.02, &mut rng);
        let mut enabled = random_subset(&defenses, 0.1, &mut rng);
        let full = |graph: &AttackGraph,
                    performed: &NodeSet,
                    enabled: &NodeSet,
                    necessity: &NodeDenseMap<bool>| {
            get_attack_surface(
                graph,
                skip_compromised,
                skip_unnecessary,
                actionable,
                performed,
                None,
                &impossible,
                enabled,
                necessity,
            )
            .unwrap()
        };
        let mut surface = full(&graph, &performed, &enabled, &necessity);
        for round in 0..40 {
            // Mostly nodes from the surface, like an attacker would pick,
            // plus some arbitrary ones (entry points, effects, defenses,
            // already performed nodes, ...).
            let surface_nodes = sorted(&graph, surface.iter().copied());
            let count = rng.random_range(0..4);
            let mut new_performed: Vec<AttackGraphNodeId> =
                surface_nodes.sample(&mut rng, count).copied().collect();
            if rng.random::<f64>() < 0.3 {
                let count = rng.random_range(1..4);
                new_performed.extend(nodes.sample(&mut rng, count));
            }
            new_performed.shuffle(&mut rng);
            let new_defenses: Vec<AttackGraphNodeId> = if rng.random::<f64>() < 0.3 {
                let count = rng.random_range(1..3);
                defenses.sample(&mut rng, count).copied().collect()
            } else {
                Vec::new()
            };
            performed.extend(new_performed.iter().copied());
            enabled.extend(new_defenses.iter().copied());

            // What a model effect can also change: necessity, and edges.
            // Biased towards nodes near the surface, where it matters.
            // Changed nodes go into `recheck` as
            // `update_attack_surface_rechecking` requires.
            let mut recheck = NodeSet::default();
            let near: Vec<AttackGraphNodeId> = sorted(
                &graph,
                surface
                    .iter()
                    .chain(&performed)
                    .flat_map(|&n| {
                        [n].into_iter()
                            .chain(graph.nodes[n].parents.iter().copied())
                    })
                    .collect::<NodeSet>(),
            );
            let pick = |rng: &mut StdRng| {
                if !near.is_empty() && rng.random::<f64>() < 0.7 {
                    *near.choose(rng).unwrap()
                } else {
                    *nodes.choose(rng).unwrap()
                }
            };
            if rng.random::<f64>() < 0.3 {
                for _ in 0..rng.random_range(1..4) {
                    let node = pick(&mut rng);
                    let value = necessity.get(node).copied().unwrap_or(true);
                    necessity.insert(node, !value);
                    recheck.insert(node);
                    recheck.extend(graph.nodes[node].children.iter().copied());
                }
                bump(&ROUNDS_CHANGING_NECESSITY);
            }
            if rng.random::<f64>() < 0.3 {
                for _ in 0..rng.random_range(1..4) {
                    let parent = pick(&mut rng);
                    let child = if rng.random::<f64>() < 0.5 {
                        pick(&mut rng)
                    } else {
                        *nodes.choose(&mut rng).unwrap()
                    };
                    if !graph.nodes[parent].children.remove(&child) {
                        graph.nodes[parent].children.insert(child);
                        graph.nodes[child].parents.insert(parent);
                    } else {
                        graph.nodes[child].parents.remove(&parent);
                    }
                    recheck.insert(child);
                }
                bump(&ROUNDS_CHANGING_EDGES);
            }

            let before = surface.clone();
            let (added, removed) = if recheck.is_empty() {
                update_attack_surface(
                    &graph,
                    &mut surface,
                    skip_compromised,
                    skip_unnecessary,
                    actionable,
                    &performed,
                    new_performed.iter().copied(),
                    &impossible,
                    &enabled,
                    new_defenses.iter().copied(),
                    &necessity,
                )
                .unwrap()
            } else {
                update_attack_surface_rechecking(
                    &graph,
                    &mut surface,
                    skip_compromised,
                    skip_unnecessary,
                    actionable,
                    &performed,
                    new_performed.iter().copied(),
                    &impossible,
                    &enabled,
                    new_defenses.iter().copied(),
                    &necessity,
                    recheck.iter().copied(),
                )
                .unwrap()
            };
            if !recheck.is_empty() && (!added.is_empty() || !removed.is_empty()) {
                bump(&RECHECK_ROUNDS_WITH_SURFACE_CHANGES);
            }
            let expected = full(&graph, &performed, &enabled, &necessity);
            let ctx = format!(
                "{label} realistic={realistic} skip_compromised={skip_compromised} \
                 skip_unnecessary={skip_unnecessary} round={round}"
            );
            assert_eq!(surface, expected, "{ctx}: surface");
            let expected_added: NodeSet = expected.difference(&before).copied().collect();
            let expected_removed: NodeSet = before.difference(&expected).copied().collect();
            assert_eq!(added, expected_added, "{ctx}: added");
            assert_eq!(removed, expected_removed, "{ctx}: removed");
        }
    }
}

#[test]
fn random_updates_match_full_rebuild() {
    let scenarios = scenarios();
    for (path, _) in &scenarios {
        for seed in 0..25 {
            random_update_case(path, seed);
        }
    }
    let get = |c: &AtomicUsize| c.load(Ordering::Relaxed);
    eprintln!(
        "{} rounds changing necessity, {} changing edges, {} of them changing the surface",
        get(&ROUNDS_CHANGING_NECESSITY),
        get(&ROUNDS_CHANGING_EDGES),
        get(&RECHECK_ROUNDS_WITH_SURFACE_CHANGES),
    );
    assert!(get(&ROUNDS_CHANGING_NECESSITY) > 1000);
    assert!(get(&ROUNDS_CHANGING_EDGES) > 1000);
    assert!(get(&RECHECK_ROUNDS_WITH_SURFACE_CHANGES) > 1000);
}
