//! `MalSimulatorSettings::record_history`: turning the episode history off
//! must not change the simulation. Every test scenario that loads offline
//! is played twice in lockstep, from separately loaded scenarios, once
//! with the history recorded and once without, under the same seed and
//! the same actions; after reset and after every step, the step outcomes
//! (model modification records included), the agent runtimes, the graph
//! state, the enabled defenses and the attack graph must be identical.
//! Without history the history reads must be empty, and with it they must
//! still work.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Debug;
use std::path::{Path, PathBuf};

use malsim_core::dyna_simulator::DynaSimulator;
use malsim_core::graph_utils::sort_by_node_id;
use malsim_core::model_effects::{AssetOp, AssetRef, AssocOp, ModEffectOp};
use malsim_core::scenario::Scenario;
use malsim_core::settings::MalSimulatorSettings;
use malsim_core::simulator::{AttackerRuntime, DefenderRuntime, SimState, Simulator, StepOutcome};
use maltoolbox_attackgraph::{AttackGraph, AttackGraphNodeId};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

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

/// Every test scenario that loads offline, with whether it is dyna-MAL.
fn scenarios() -> Vec<(PathBuf, bool)> {
    let mut files = Vec::new();
    scenario_files(&scenario_dir(), &mut files);
    files
        .into_iter()
        .filter(|path| !path.to_string_lossy().contains("git_url"))
        .filter(|path| Scenario::load_from_file(path).is_ok())
        .map(|path| {
            let name = path.to_string_lossy();
            let dyna = name.contains("dynamal") || name.contains("dynamic_");
            (path, dyna)
        })
        .collect()
}

struct Driver {
    sim: Sim,
    /// Every node key this run has seen, with its stable node id. Two
    /// runs of a dyna scenario can give the nodes a model effect creates
    /// different slot keys (a pre-existing nondeterminism, independent of
    /// the history), so the runs are compared by stable id, never by key.
    ids: HashMap<AttackGraphNodeId, i64>,
}

enum Sim {
    Static(Simulator),
    Dyna(DynaSimulator),
}

/// What one step returned, in a form two runs can be compared by.
type StepResult = Result<(String, Vec<String>), String>;

impl Driver {
    fn new(path: &Path, dyna: bool) -> Driver {
        // Loaded separately for each driver: the two runs must not share
        // a graph or model.
        let scenario = Scenario::load_from_file(path).unwrap();
        let sim = if dyna {
            let mut sim = DynaSimulator::new(scenario.attack_graph.clone(), scenario.model.clone());
            sim.restore_model().unwrap();
            Sim::Dyna(sim)
        } else {
            Sim::Static(Simulator::new(scenario.attack_graph.clone()))
        };
        Driver {
            sim,
            ids: HashMap::new(),
        }
    }

    fn restore_model(&mut self) {
        if let Sim::Dyna(s) = &mut self.sim {
            s.restore_model().unwrap();
        }
    }

    fn reset(
        &mut self,
        path: &Path,
        settings: &MalSimulatorSettings,
        seed: u64,
    ) -> Result<(), String> {
        let scenario = Scenario::load_from_file(path).unwrap();
        let agents = scenario
            .flatten_agents(&mut StdRng::seed_from_u64(seed))
            .unwrap();
        let result = match &mut self.sim {
            Sim::Static(s) => s.reset(settings, agents, seed).map(|_| ()),
            Sim::Dyna(s) => s.reset(settings, agents, seed).map(|_| ()),
        }
        .map_err(|e| format!("{e:?}"));
        self.learn_ids();
        result
    }

    fn state(&self) -> &SimState {
        match &self.sim {
            Sim::Static(s) => s.state().unwrap(),
            Sim::Dyna(s) => s.state().unwrap(),
        }
    }

    fn graph(&self) -> std::cell::Ref<'_, AttackGraph> {
        match &self.sim {
            Sim::Static(s) => s.graph().borrow(),
            Sim::Dyna(s) => s.graph().borrow(),
        }
    }

    fn learn_ids(&mut self) {
        let pairs: Vec<_> = self.graph().nodes.iter().map(|(k, n)| (k, n.id)).collect();
        for (key, id) in pairs {
            if let Some(old) = self.ids.insert(key, id) {
                assert_eq!(old, id, "slot key {key:?} named two node ids");
            }
        }
    }

    fn id(&self, key: AttackGraphNodeId) -> i64 {
        *self
            .ids
            .get(&key)
            .unwrap_or_else(|| panic!("node key {key:?} never seen in the graph"))
    }

    /// The key of the live node with stable id `id`.
    fn key(&self, id: i64) -> AttackGraphNodeId {
        let graph = self.graph();
        graph
            .nodes
            .iter()
            .find(|(_, n)| n.id == id)
            .map(|(k, _)| k)
            .unwrap_or_else(|| panic!("no live node with id {id}"))
    }

    fn set<'a>(&self, keys: impl IntoIterator<Item = &'a AttackGraphNodeId>) -> Vec<i64> {
        let mut v: Vec<i64> = keys.into_iter().map(|&k| self.id(k)).collect();
        v.sort();
        v
    }

    fn list<'a>(&self, keys: impl IntoIterator<Item = &'a AttackGraphNodeId>) -> Vec<i64> {
        keys.into_iter().map(|&k| self.id(k)).collect()
    }

    fn map<'a, V: Debug + 'a>(
        &self,
        entries: impl IntoIterator<Item = (AttackGraphNodeId, &'a V)>,
    ) -> Vec<(i64, String)> {
        let mut v: Vec<_> = entries
            .into_iter()
            .map(|(k, val)| (self.id(k), format!("{val:?}")))
            .collect();
        v.sort();
        v
    }

    /// `value`'s `Debug` text with every node key replaced by its id.
    fn debug(&self, value: &impl Debug) -> String {
        self.replace_keys(&format!("{value:?}"))
    }

    /// `text` with every node key replaced by its id.
    fn replace_keys(&self, text: &str) -> String {
        let marker = "AttackGraphNodeId(";
        let mut out = String::new();
        let mut rest = text;
        while let Some(at) = rest.find(marker) {
            out.push_str(&rest[..at]);
            let after = &rest[at + marker.len()..];
            let close = after.find(')').unwrap();
            let key = self
                .ids
                .keys()
                .find(|k| format!("{k:?}") == format!("{marker}{})", &after[..close]))
                .copied()
                .unwrap_or_else(|| panic!("unknown key in {text}"));
            out.push_str(&format!("#{}", self.id(key)));
            rest = &after[close + 1..];
        }
        out.push_str(rest);
        out
    }

    fn step(&mut self, actions: &HashMap<String, Vec<AttackGraphNodeId>>) -> StepResult {
        let result = match &mut self.sim {
            Sim::Static(s) => s.step(actions).map(|o| (o, Vec::new())),
            Sim::Dyna(s) => s.step(actions).map(|o| {
                let ops = o.step_modification_record.iter().map(op_key).collect();
                (o.step, ops)
            }),
        }
        .map_err(|e| format!("{e:?}"));
        self.learn_ids();
        result
            .map(|(o, ops)| (self.outcome_key(&o), ops))
            .map_err(|e| self.replace_keys(&e))
    }

    /// A `StepOutcome` by stable id, its sets sorted.
    fn outcome_key(&self, o: &StepOutcome) -> String {
        let attackers: BTreeMap<_, _> = o
            .attackers
            .iter()
            .map(|(n, a)| {
                (
                    n,
                    (
                        self.set(&a.step_performed_nodes),
                        self.set(&a.step_attempted_nodes),
                    ),
                )
            })
            .collect();
        let defenders: BTreeMap<_, _> = o
            .defenders
            .iter()
            .map(|(n, d)| {
                (
                    n,
                    (self.set(&d.step_observed_nodes), self.debug(&d.step_logs)),
                )
            })
            .collect();
        format!(
            "{attackers:?} {defenders:?} {:?}",
            self.set(&o.step_enabled_defenses)
        )
    }

    fn attacker_key(&self, a: &AttackerRuntime) -> String {
        format!(
            "{:?}",
            (
                self.set(&a.entry_points),
                self.set(&a.goals),
                a.actionable_steps.as_ref().map(|s| self.set(s)),
                self.set(&a.performed_nodes),
                self.list(&a.performed_history),
                self.set(&a.attempted_nodes),
                self.set(&a.action_surface),
                self.map(a.num_attempts.iter().map(|(&k, v)| (k, v))),
                a.iteration,
                a.ttc_dist_overrides
                    .as_ref()
                    .map(|m| self.map(m.iter().map(|(&k, v)| (k, v)))),
                self.map(a.ttc_values.iter().map(|(&k, v)| (k, v))),
                self.set(&a.impossible_steps),
            )
        )
    }

    fn defender_key(&self, d: &DefenderRuntime) -> String {
        format!(
            "{:?}",
            (
                d.actionable_steps.as_ref().map(|s| self.set(s)),
                d.observable_steps.as_ref().map(|s| self.set(s)),
                d.false_positive_rates
                    .as_ref()
                    .map(|m| self.map(m.iter().map(|(&k, v)| (k, v)))),
                d.false_negative_rates
                    .as_ref()
                    .map(|m| self.map(m.iter().map(|(&k, v)| (k, v)))),
                self.set(&d.performed_nodes),
                self.set(&d.compromised_nodes),
                self.set(&d.observed_nodes),
                self.set(&d.action_surface),
                d.iteration,
                self.debug(&d.logs),
            )
        )
    }

    /// Everything about the current state the history must not influence,
    /// by stable id.
    fn state_key(&self) -> Vec<String> {
        let s = self.state();
        let g = &s.graph_state;
        let mut out = vec![
            format!(
                "ttc {:?}",
                self.map(g.ttc_values.iter().map(|(&k, v)| (k, v)))
            ),
            format!("pre-enabled {:?}", self.set(&g.pre_enabled_defenses)),
            format!("impossible {:?}", self.set(&g.impossible_attack_steps)),
            format!("necessity {:?}", self.map(g.necessity_per_node.iter())),
            format!("enabled {:?}", self.set(&s.enabled_defenses)),
            format!("done {} iteration {}", s.done(), s.history().iteration()),
        ];
        for (name, a) in &s.attackers {
            out.push(format!("attacker {name} {}", self.attacker_key(a)));
        }
        for (name, d) in &s.defenders {
            out.push(format!("defender {name} {}", self.defender_key(d)));
        }
        let graph = self.graph();
        let mut nodes: Vec<_> = graph
            .nodes
            .values()
            .map(|n| {
                (
                    n.id,
                    n.model_asset,
                    n.name.to_string(),
                    self.set(&n.children),
                )
            })
            .collect();
        nodes.sort();
        out.push(format!("graph {nodes:?}"));
        out
    }
}

fn asset_key(a: &AssetRef) -> String {
    format!("{}:{}:{}", a.id, a.asset_type, a.name)
}

/// A `ModEffectOp` with the hash maps of a removal snapshot sorted.
fn op_key(op: &ModEffectOp) -> String {
    match op {
        ModEffectOp::Asset(AssetOp::Added { asset }) => format!("+asset {}", asset_key(asset)),
        ModEffectOp::Asset(AssetOp::Removed { asset, snapshot }) => {
            let fs = &snapshot.final_state;
            let assocs: BTreeMap<_, _> = fs
                .associated_assets
                .iter()
                .map(|(f, ids)| {
                    let mut ids: Vec<_> = ids.iter().copied().collect();
                    ids.sort();
                    (f, ids)
                })
                .collect();
            let defenses: BTreeMap<_, _> =
                fs.defenses.iter().map(|(k, v)| (k, v.to_bits())).collect();
            format!(
                "-asset {} snapshot {} {} {} {:?} {assocs:?} {defenses:?}",
                asset_key(asset),
                snapshot.name,
                fs.id,
                fs.asset_type,
                fs.extras
            )
        }
        ModEffectOp::Assoc(AssocOp::Added {
            left,
            field_name,
            right,
        }) => format!(
            "+assoc {} {field_name} {}",
            asset_key(left),
            asset_key(right)
        ),
        ModEffectOp::Assoc(AssocOp::Removed {
            left,
            field_name,
            right,
        }) => format!(
            "-assoc {} {field_name} {}",
            asset_key(left),
            asset_key(right)
        ),
    }
}

/// Everything about the two runs' current states that the history must
/// not influence.
fn assert_same_state(label: &str, rec: &Driver, plain: &Driver) {
    let (a, b) = (rec.state_key(), plain.state_key());
    assert_eq!(a.len(), b.len(), "{label}: agents");
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x, y, "{label}");
    }
}

/// The history reads of a run without history: all empty.
fn assert_unrecorded(label: &str, plain: &Driver) {
    let state = plain.state();
    let history = state.history();
    let iteration = history.iteration();
    assert!(!history.is_recorded(), "{label}");
    assert!(history.modification_record().is_empty(), "{label}");
    for k in 0..=iteration + 1 {
        assert!(history.recording(k).is_none(), "{label}: recording({k})");
        assert!(state.snapshot_at(k).is_none(), "{label}: snapshot_at({k})");
        assert!(
            state.episode_record().snapshot_at(k).is_none(),
            "{label}: archived snapshot_at({k})"
        );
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

/// One action (or none) per agent from its surface, preferring nodes with
/// model effects half of the time.
fn actions(
    graph: &AttackGraph,
    state: &SimState,
    rng: &mut StdRng,
) -> HashMap<String, Vec<AttackGraphNodeId>> {
    let surfaces = state
        .attackers
        .iter()
        .map(|(n, a)| (n, &a.action_surface))
        .chain(state.defenders.iter().map(|(n, d)| (n, &d.action_surface)));
    let mut out = HashMap::new();
    for (name, surface) in surfaces {
        let mut surface: Vec<_> = surface.iter().copied().collect();
        sort_by_node_id(graph, &mut surface);
        let effects: Vec<_> = surface
            .iter()
            .copied()
            .filter(|&id| has_model_effects(graph, id))
            .collect();
        let pool = if !effects.is_empty() && rng.random_bool(0.5) {
            effects
        } else {
            surface
        };
        if !pool.is_empty() && rng.random_bool(0.85) {
            out.insert(name.clone(), vec![pool[rng.random_range(0..pool.len())]]);
        }
    }
    out
}

#[derive(Debug, Default)]
struct Coverage {
    episodes: usize,
    dyna_episodes: usize,
    steps: usize,
    steps_with_modifications: usize,
    modifications: usize,
    asset_removals: usize,
    assoc_ops: usize,
    rejected_steps: usize,
}

/// Plays `path` with and without history in lockstep for `episodes`
/// episodes of up to `steps` steps on the same two simulators (so resets
/// after a used episode are covered too).
fn run(cov: &mut Coverage, path: &Path, dyna: bool, seed: u64, episodes: u64, steps: u64) {
    let name = path.file_name().unwrap().to_string_lossy().into_owned();
    let base = Scenario::load_from_file(path).unwrap().sim_settings;
    let recorded = MalSimulatorSettings {
        record_history: true,
        ..base
    };
    let unrecorded = MalSimulatorSettings {
        record_history: false,
        ..base
    };
    let mut rec = Driver::new(path, dyna);
    let mut plain = Driver::new(path, dyna);
    let mut rng = StdRng::seed_from_u64(seed);
    for episode in 0..episodes {
        rec.restore_model();
        plain.restore_model();
        let ep_seed = seed * 100 + episode;
        let label = format!("{name} dyna={dyna} seed={ep_seed}");
        let r = rec.reset(path, &recorded, ep_seed);
        let p = plain.reset(path, &unrecorded, ep_seed);
        assert_eq!(r, p, "{label}: reset");
        if r.is_err() {
            continue;
        }
        cov.episodes += 1;
        if dyna {
            cov.dyna_episodes += 1;
        }
        assert_same_state(&format!("{label} reset"), &rec, &plain);
        assert!(rec.state().history().is_recorded());
        assert_unrecorded(&format!("{label} reset"), &plain);

        let mut modification_count = 0;
        for step in 0..steps {
            if rec.state().done() {
                break;
            }
            let acts = actions(&rec.graph(), rec.state(), &mut rng);
            // The same actions for the other run, by stable id.
            let plain_acts: HashMap<String, Vec<AttackGraphNodeId>> = acts
                .iter()
                .map(|(n, keys)| {
                    (
                        n.clone(),
                        keys.iter().map(|&k| plain.key(rec.id(k))).collect(),
                    )
                })
                .collect();
            let r = rec.step(&acts);
            let p = plain.step(&plain_acts);
            let label = format!("{label} step {step}");
            assert_eq!(r, p, "{label}: step outcome");
            let Ok((_, ops)) = r else {
                // A rejected step (e.g. an action a model effect removed):
                // both rejected it the same way; the episode ends here.
                cov.rejected_steps += 1;
                break;
            };
            cov.steps += 1;
            if !ops.is_empty() {
                cov.steps_with_modifications += 1;
            }
            cov.modifications += ops.len();
            cov.asset_removals += ops.iter().filter(|o| o.starts_with("-asset")).count();
            cov.assoc_ops += ops.iter().filter(|o| o.contains("assoc")).count();
            modification_count += ops.len();
            assert_same_state(&label, &rec, &plain);
            assert_unrecorded(&label, &plain);
        }

        // The recorded run's history still works.
        let state = rec.state();
        let history = state.history();
        assert_eq!(
            history.modification_record().len(),
            modification_count,
            "{label}: recorded modification_record"
        );
        for k in 0..=history.iteration() {
            assert!(state.snapshot_at(k).is_some(), "{label}: snapshot_at({k})");
            if k > 0 {
                assert!(history.recording(k).is_some(), "{label}: recording({k})");
            }
        }
    }
}

#[test]
fn unrecorded_history_does_not_change_the_simulation() {
    let mut cov = Coverage::default();
    for (i, (path, dyna)) in scenarios().into_iter().enumerate() {
        for seed in 0..3 {
            run(&mut cov, &path, dyna, i as u64 * 10 + seed, 3, 80);
        }
    }
    eprintln!("record_history coverage: {cov:#?}");
    assert!(cov.episodes > 100, "too few episodes ran");
    assert!(cov.dyna_episodes > 50, "too few dyna episodes ran");
    assert!(cov.steps > 5_000, "too few steps ran");
    assert!(
        cov.steps_with_modifications > 500,
        "too few model effects ran"
    );
    assert!(cov.asset_removals > 100, "too few asset removals");
    assert!(cov.assoc_ops > 1_000, "too few association ops");
}

/// The setting can change between episodes of one simulator: the history
/// follows the setting given at each reset.
#[test]
fn record_history_follows_each_reset() {
    let path = scenario_dir().join("dynamic_stress_scenario.yml");
    let base = Scenario::load_from_file(&path).unwrap().sim_settings;
    let mut sim = Driver::new(&path, true);
    let mut rng = StdRng::seed_from_u64(7);
    for (episode, record_history) in [true, false, true, false].into_iter().enumerate() {
        sim.restore_model();
        let settings = MalSimulatorSettings {
            record_history,
            ..base
        };
        sim.reset(&path, &settings, episode as u64).unwrap();
        let mut steps = 0;
        for _ in 0..20 {
            if sim.state().done() {
                break;
            }
            let acts = actions(&sim.graph(), sim.state(), &mut rng);
            if sim.step(&acts).is_err() {
                break;
            }
            steps += 1;
        }
        let state = sim.state();
        assert_eq!(state.history().is_recorded(), record_history);
        assert_eq!(state.history().iteration(), steps);
        assert_eq!(state.snapshot_at(steps).is_some(), record_history);
        assert_eq!(state.snapshot_at(0).is_some(), record_history);
    }
}

#[test]
fn record_history_round_trips_through_settings_values() {
    assert!(MalSimulatorSettings::default().record_history);
    let off = MalSimulatorSettings {
        record_history: false,
        ..MalSimulatorSettings::default()
    };
    let value = off.to_value();
    assert_eq!(value["record_history"], serde_json::json!(false));
    assert_eq!(MalSimulatorSettings::from_value(&value).unwrap(), off);
    let missing = serde_json::json!({});
    assert!(
        MalSimulatorSettings::from_value(&missing)
            .unwrap()
            .record_history
    );
    let bad = serde_json::json!({"record_history": "no"});
    assert!(MalSimulatorSettings::from_value(&bad).is_err());
}

/// A scenario's `sim_settings` can turn the history off.
#[test]
fn scenario_sim_settings_set_record_history() {
    let path = scenario_dir().join("wiper_scenario.yml");
    let mut dict = malsim_core::scenario::load_scenario_dict(&path).unwrap();
    assert!(
        Scenario::from_dict(&dict)
            .unwrap()
            .sim_settings
            .record_history
    );
    dict["sim_settings"]["record_history"] = serde_json::json!(false);
    let scenario = Scenario::from_dict(&dict).unwrap();
    assert!(!scenario.sim_settings.record_history);
    // Saved and loaded again, it stays off.
    assert_eq!(
        scenario.sim_settings.to_value()["record_history"],
        serde_json::json!(false)
    );
}
