//! Per-episode step history kept inside [`SimState`], so the state at any
//! earlier iteration of the current episode can be rebuilt on demand
//! ([`SimState::snapshot_at`]), plus the per-step `recording` and the
//! dyna path's accumulated modification record.
//!
//! This is what lets the Python `MalSimulator`/`DynaMalSimulator` hold no
//! state of their own: `agent_states`, `sim_state` and `recording` are
//! translated from the native simulator on access, and an
//! `AttackerState`/`DefenderState`'s `previous_state` is rebuilt from this
//! history when it is read (`PORTING_NOTES.md` §14).
//!
//! The history stores, per step, only what that step *added* (and the
//! action-surface diff), so rebuilding iteration `k` is "clone the current
//! state, undo the steps after `k`, newest first". Rebuilding the previous
//! iteration, the common case, therefore costs one undo.

use std::collections::BTreeMap;

use maltoolbox_attackgraph::AttackGraphNodeId;

use crate::dyna_graph_state::GraphStateDelta;
use crate::event_logger::LogEntry;
use crate::graph_state::GraphState;
use crate::model_effects::ModEffectOp;
use crate::simulator::{AttackerRuntime, DefenderRuntime, SimState};
use crate::types::{NodeMap, NodeSet};

/// What one step changed for one attacker.
#[derive(Debug, Clone, Default)]
pub(crate) struct AttackerStepRecord {
    /// The nodes the step reported as compromised, as reported (the
    /// `step_performed_nodes` delta) - what `performed_nodes_order` keys.
    pub(crate) step_performed_nodes: NodeSet,
    /// `performed_history.len()` before the step; the nodes after it are
    /// the ones this step compromised, repeats included.
    pub(crate) performed_history_len: usize,
    /// Nodes this step newly added to `performed_nodes`, in the order
    /// they were added.
    pub(crate) new_performed_nodes: Vec<AttackGraphNodeId>,
    /// Nodes this step newly added to `attempted_nodes`.
    pub(crate) new_attempted_nodes: NodeSet,
    /// Every node attempted this step (each bumped `num_attempts` by one).
    pub(crate) step_attempted_nodes: NodeSet,
    pub(crate) surface_added: NodeSet,
    pub(crate) surface_removed: NodeSet,
}

/// What one step changed for one defender.
#[derive(Debug, Clone, Default)]
pub(crate) struct DefenderStepRecord {
    /// The defenses the step reported as enabled, as reported (the
    /// `step_performed_nodes` delta) - what `performed_nodes_order` keys.
    pub(crate) step_performed_nodes: NodeSet,
    pub(crate) new_performed_nodes: NodeSet,
    pub(crate) new_compromised_nodes: NodeSet,
    pub(crate) new_observed_nodes: NodeSet,
    /// `logs.len()` before the step.
    pub(crate) logs_len: usize,
    pub(crate) surface_added: NodeSet,
    pub(crate) surface_removed: NodeSet,
}

/// What one step changed, for undoing it.
#[derive(Debug, Clone, Default)]
pub(crate) struct StepRecord {
    pub(crate) attackers: BTreeMap<String, AttackerStepRecord>,
    pub(crate) defenders: BTreeMap<String, DefenderStepRecord>,
    /// Defenses this step newly added to `enabled_defenses`.
    pub(crate) new_enabled_defenses: NodeSet,
    /// What the step's model-effect folds changed in `graph_state` (empty
    /// for steps without model effects).
    pub(crate) graph_state_delta: GraphStateDelta,
    /// `modification_record.len()` before the step.
    pub(crate) modification_record_len: usize,
    /// This step's `recording` entry: per agent, the nodes it newly
    /// performed, requested actions first (in request order), then the
    /// rest (effects) in the order they were performed.
    pub(crate) recording: BTreeMap<String, Vec<AttackGraphNodeId>>,
}

/// The step history of the current episode - see module docs.
///
/// With `MalSimulatorSettings::record_history` off it keeps only the
/// iteration count: no step records, no recording, no modification
/// record, and no earlier iteration can be rebuilt.
#[derive(Debug, Clone, Default)]
pub struct EpisodeHistory {
    /// Per agent, the nodes it had performed right after reset (what
    /// `performed_nodes_order[0]` holds).
    reset_performed: BTreeMap<String, NodeSet>,
    steps: Vec<StepRecord>,
    modification_record: Vec<ModEffectOp>,
    /// Whether steps are recorded (`MalSimulatorSettings::record_history`).
    recorded: bool,
    /// The number of steps since reset, kept also when `recorded` is off.
    iteration: u64,
}

impl EpisodeHistory {
    pub(crate) fn from_reset(
        attackers: &BTreeMap<String, AttackerRuntime>,
        defenders: &BTreeMap<String, DefenderRuntime>,
        recorded: bool,
    ) -> EpisodeHistory {
        if !recorded {
            return EpisodeHistory {
                recorded,
                ..EpisodeHistory::default()
            };
        }
        let reset_performed = attackers
            .iter()
            .map(|(name, a)| (name.clone(), a.performed_nodes.clone()))
            .chain(
                defenders
                    .iter()
                    .map(|(name, d)| (name.clone(), d.performed_nodes.clone())),
            )
            .collect();
        EpisodeHistory {
            reset_performed,
            steps: Vec::new(),
            modification_record: Vec::new(),
            recorded,
            iteration: 0,
        }
    }

    /// Whether this history records steps (`MalSimulatorSettings::
    /// record_history`). When it does not, `recording` is always `None`,
    /// `modification_record` is empty and `snapshot_at` returns `None`.
    pub fn is_recorded(&self) -> bool {
        self.recorded
    }

    /// The current iteration: the number of steps since reset.
    pub fn iteration(&self) -> u64 {
        self.iteration
    }

    /// Every model modification of this episode, in the order applied.
    /// Always empty for the static `Simulator`, and when history is not
    /// recorded (`is_recorded`).
    pub fn modification_record(&self) -> &[ModEffectOp] {
        &self.modification_record
    }

    /// The recording of step `iteration` (1-based: the step that took the
    /// simulator from `iteration - 1` to `iteration`): per agent, the nodes
    /// it newly performed, requested actions first. `None` for an
    /// iteration that has not happened, and always when history is not
    /// recorded (`is_recorded`).
    pub fn recording(&self, iteration: u64) -> Option<&BTreeMap<String, Vec<AttackGraphNodeId>>> {
        let index = usize::try_from(iteration).ok()?.checked_sub(1)?;
        self.steps.get(index).map(|s| &s.recording)
    }

    pub(crate) fn push_step(&mut self, record: StepRecord) {
        self.iteration += 1;
        if self.recorded {
            self.steps.push(record);
        }
    }

    /// Appends a step's model modifications (copied only if recorded).
    pub(crate) fn extend_modification_record(&mut self, ops: &[ModEffectOp]) {
        if self.recorded {
            self.modification_record.extend_from_slice(ops);
        }
    }

    /// `performed_nodes_order` of agent `name` at `iteration`: iteration ->
    /// nodes performed then, for every iteration up to `iteration` in which
    /// it performed something (0 is reset).
    fn performed_nodes_order(&self, name: &str, iteration: u64) -> BTreeMap<u64, NodeSet> {
        let mut order = BTreeMap::new();
        if let Some(at_reset) = self.reset_performed.get(name) {
            if !at_reset.is_empty() {
                order.insert(0, at_reset.clone());
            }
        }
        for (index, step) in self.steps.iter().take(iteration as usize).enumerate() {
            let performed = step
                .attackers
                .get(name)
                .map(|a| &a.step_performed_nodes)
                .or_else(|| step.defenders.get(name).map(|d| &d.step_performed_nodes));
            if let Some(performed) = performed {
                if !performed.is_empty() {
                    order.insert(index as u64 + 1, performed.clone());
                }
            }
        }
        order
    }
}

/// The state of one attacker at some iteration - the fields of
/// `AttackerRuntime` an `AttackerState` exposes, plus its
/// `performed_nodes_order`.
#[derive(Debug, Clone, PartialEq)]
pub struct AttackerSnapshot {
    pub entry_points: NodeSet,
    pub goals: NodeSet,
    pub performed_nodes: NodeSet,
    pub attempted_nodes: NodeSet,
    pub action_surface: NodeSet,
    pub num_attempts: NodeMap<u64>,
    pub ttc_values: NodeMap<f64>,
    pub impossible_steps: NodeSet,
    pub performed_nodes_order: BTreeMap<u64, NodeSet>,
    pub iteration: u64,
}

/// The state of one defender at some iteration - see `AttackerSnapshot`.
#[derive(Debug, Clone, PartialEq)]
pub struct DefenderSnapshot {
    pub performed_nodes: NodeSet,
    pub compromised_nodes: NodeSet,
    pub observed_nodes: NodeSet,
    pub action_surface: NodeSet,
    pub logs: Vec<LogEntry>,
    pub performed_nodes_order: BTreeMap<u64, NodeSet>,
    pub iteration: u64,
}

/// The whole simulator state at some iteration of the current episode -
/// what [`SimState::snapshot_at`] rebuilds.
#[derive(Debug, Clone)]
pub struct StateSnapshot {
    pub iteration: u64,
    pub graph_state: GraphState,
    pub enabled_defenses: NodeSet,
    /// The modification record up to this iteration (dyna only).
    pub modification_record: Vec<ModEffectOp>,
    pub attackers: BTreeMap<String, AttackerSnapshot>,
    pub defenders: BTreeMap<String, DefenderSnapshot>,
}

fn undo_surface(surface: &mut NodeSet, added: &NodeSet, removed: &NodeSet) {
    for id in added {
        surface.remove(id);
    }
    surface.extend(removed.iter().copied());
}

/// `(added, removed)` going from `before` to `after`.
pub(crate) fn surface_diff(before: &NodeSet, after: &NodeSet) -> (NodeSet, NodeSet) {
    (
        after.difference(before).copied().collect(),
        before.difference(after).copied().collect(),
    )
}

/// The recording order of `new_nodes`: the `requested` ones first, in
/// request order, then the rest in `rest_order`'s order.
pub(crate) fn recording_order(
    requested: &[AttackGraphNodeId],
    new_nodes: &NodeSet,
    rest_order: impl IntoIterator<Item = AttackGraphNodeId>,
) -> Vec<AttackGraphNodeId> {
    let mut out: Vec<AttackGraphNodeId> = requested
        .iter()
        .copied()
        .filter(|id| new_nodes.contains(id))
        .collect();
    out.extend(
        rest_order
            .into_iter()
            .filter(|id| new_nodes.contains(id) && !requested.contains(id)),
    );
    out
}

/// A copy of an episode's state and history, without the RNG: enough to
/// rebuild any iteration of it (`snapshot_at`) after the simulator has
/// moved on to a new episode.
#[derive(Debug, Clone)]
pub struct EpisodeRecord {
    graph_state: GraphState,
    enabled_defenses: NodeSet,
    attackers: BTreeMap<String, AttackerRuntime>,
    defenders: BTreeMap<String, DefenderRuntime>,
    history: EpisodeHistory,
}

impl EpisodeRecord {
    /// The step history of the episode.
    pub fn history(&self) -> &EpisodeHistory {
        &self.history
    }

    /// Same as [`SimState::snapshot_at`].
    pub fn snapshot_at(&self, iteration: u64) -> Option<StateSnapshot> {
        snapshot_at(
            &self.graph_state,
            &self.enabled_defenses,
            &self.attackers,
            &self.defenders,
            &self.history,
            iteration,
        )
    }
}

impl SimState {
    /// The step history of the current episode.
    pub fn history(&self) -> &EpisodeHistory {
        &self.history
    }

    /// The state at `iteration` (0 is right after reset) of the current
    /// episode, rebuilt from the current state and the step history.
    /// `None` for an iteration after the current one. Always `None` when
    /// history is not recorded (`EpisodeHistory::is_recorded`), also for
    /// the current iteration: its `performed_nodes_order` and
    /// `modification_record` come from the history.
    pub fn snapshot_at(&self, iteration: u64) -> Option<StateSnapshot> {
        snapshot_at(
            &self.graph_state,
            &self.enabled_defenses,
            &self.attackers,
            &self.defenders,
            &self.history,
            iteration,
        )
    }

    /// A copy of this episode's state and history, without the RNG.
    pub fn episode_record(&self) -> EpisodeRecord {
        EpisodeRecord {
            graph_state: self.graph_state.clone(),
            enabled_defenses: self.enabled_defenses.clone(),
            attackers: self.attackers.clone(),
            defenders: self.defenders.clone(),
            history: self.history.clone(),
        }
    }
}

fn snapshot_at(
    graph_state: &GraphState,
    enabled_defenses: &NodeSet,
    attackers: &BTreeMap<String, AttackerRuntime>,
    defenders: &BTreeMap<String, DefenderRuntime>,
    history: &EpisodeHistory,
    iteration: u64,
) -> Option<StateSnapshot> {
    if !history.recorded || iteration > history.iteration() {
        return None;
    }
    let mut attackers = attackers.clone();
    let mut defenders = defenders.clone();
    let mut graph_state = graph_state.clone();
    let mut enabled_defenses = enabled_defenses.clone();
    let mut modification_record_len = history.modification_record.len();

    for step in history.steps[iteration as usize..].iter().rev() {
        for (name, record) in &step.attackers {
            let Some(a) = attackers.get_mut(name) else {
                continue;
            };
            for id in &record.new_performed_nodes {
                a.performed_nodes.remove(id);
            }
            a.performed_history.truncate(record.performed_history_len);
            for id in &record.new_attempted_nodes {
                a.attempted_nodes.remove(id);
            }
            for id in &record.step_attempted_nodes {
                if let Some(count) = a.num_attempts.get_mut(id) {
                    *count -= 1;
                    if *count == 0 {
                        a.num_attempts.remove(id);
                    }
                }
            }
            undo_surface(
                &mut a.action_surface,
                &record.surface_added,
                &record.surface_removed,
            );
            a.iteration -= 1;
        }
        for (name, record) in &step.defenders {
            let Some(d) = defenders.get_mut(name) else {
                continue;
            };
            for id in &record.new_performed_nodes {
                d.performed_nodes.remove(id);
            }
            for id in &record.new_compromised_nodes {
                d.compromised_nodes.remove(id);
            }
            for id in &record.new_observed_nodes {
                d.observed_nodes.remove(id);
            }
            d.logs.truncate(record.logs_len);
            undo_surface(
                &mut d.action_surface,
                &record.surface_added,
                &record.surface_removed,
            );
            d.iteration -= 1;
        }
        let delta = &step.graph_state_delta;
        for id in &delta.new_nodes {
            graph_state.ttc_values.remove(id);
            graph_state.pre_enabled_defenses.remove(id);
            graph_state.impossible_attack_steps.remove(id);
            enabled_defenses.remove(id);
        }
        // Remove before inserting: a SecondaryMap ignores an insert of an older
        // key while a newer key holds the slot.
        for (&id, prior) in &delta.necessity_prior {
            if prior.is_none() {
                graph_state.necessity_per_node.remove(id);
            }
        }
        for (&id, prior) in &delta.necessity_prior {
            if let Some(v) = *prior {
                graph_state.necessity_per_node.insert(id, v);
            }
        }
        for id in &step.new_enabled_defenses {
            enabled_defenses.remove(id);
        }
        modification_record_len = step.modification_record_len;
    }

    let attackers = attackers
        .into_iter()
        .map(|(name, a)| {
            let performed_nodes_order = history.performed_nodes_order(&name, iteration);
            let snapshot = AttackerSnapshot {
                entry_points: a.entry_points,
                goals: a.goals,
                performed_nodes: a.performed_nodes,
                attempted_nodes: a.attempted_nodes,
                action_surface: a.action_surface,
                num_attempts: a.num_attempts,
                ttc_values: a.ttc_values,
                impossible_steps: a.impossible_steps,
                performed_nodes_order,
                iteration: a.iteration,
            };
            (name, snapshot)
        })
        .collect();
    let defenders = defenders
        .into_iter()
        .map(|(name, d)| {
            let performed_nodes_order = history.performed_nodes_order(&name, iteration);
            let snapshot = DefenderSnapshot {
                performed_nodes: d.performed_nodes,
                compromised_nodes: d.compromised_nodes,
                observed_nodes: d.observed_nodes,
                action_surface: d.action_surface,
                logs: d.logs,
                performed_nodes_order,
                iteration: d.iteration,
            };
            (name, snapshot)
        })
        .collect();

    Some(StateSnapshot {
        iteration,
        graph_state,
        enabled_defenses,
        modification_record: history.modification_record[..modification_record_len].to_vec(),
        attackers,
        defenders,
    })
}
