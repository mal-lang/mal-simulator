from __future__ import annotations
from enum import Enum
from dataclasses import dataclass, field


class TTCMode(Enum):
    """
    Describes how to use the probability distributions in the attack graph.
    """

    EFFORT_BASED_PER_STEP_SAMPLE = 0
    PER_STEP_SAMPLE = 1
    PRE_SAMPLE = 2
    EXPECTED_VALUE = 3
    DISABLED = 4


class RewardMode(Enum):
    """Two different ways to generate rewards"""

    CUMULATIVE = 1  # Reward calculated on all previous steps actions
    ONE_OFF = 2  # Reward calculated only for current step actions
    EXPECTED_TTC = 3  # Penalty calculated based on expected TTC value
    SAMPLE_TTC = 4  # Penalty calculated based on sampled TTC value


@dataclass
class AttackSurfaceSettings:
    """Settings for how to calculate the attack surface"""

    # attack_surface_skip_compromised
    # - if true do not add already compromised nodes to the attack surface
    skip_compromised: bool = True
    # attack_surface_skip_unnecessary
    # - if true do not add unnecessary nodes to the attack surface
    skip_unnecessary: bool = False


@dataclass
class MalSimulatorSettings:
    """Contains settings used in MalSimulator"""

    # uncompromise_untraversable_steps
    # - Uncompromise (evict attacker) from nodes/steps that are no longer
    #   traversable (often because a defense kicked in) if set to True
    # otherwise:
    # - Leave the node/step compromised even after it becomes untraversable
    uncompromise_untraversable_steps: bool = False

    # ttc_mode
    # - mode to sample TTCs on attack steps
    ttc_mode: TTCMode = TTCMode.DISABLED

    # seed
    # - optionally run deterministic simulations with seed
    seed: int | None = None

    attack_surface: AttackSurfaceSettings = field(default_factory=AttackSurfaceSettings)

    # If set to True, each attacker compromises/performs their
    # entry point nodes at the start of the simulation
    compromise_entrypoints_at_start: bool = True

    # run_defense_step_bernoullis
    # - if true, sample defense step bernoullis to decide their initial states
    run_defense_step_bernoullis: bool = True
    # run_attack_step_bernoullis
    # - if true, sample attack step bernoullis to decide if they are impossible/exists
    run_attack_step_bernoullis: bool = True

    # record_history
    # - if true, the native simulator keeps the episode history that its
    #   `agent_states_native`/`sim_state_native`/`recording_native`/
    #   `Episode` reads are rebuilt from. If false, those reads raise
    #   ValueError, but memory no longer grows with the episode. The Python
    #   simulators keep their own state and do not read the native history.
    record_history: bool = True

    def __post_init__(self) -> None:
        """Allow ttc/reward mode to be given as strings - convert to enums"""
        if isinstance(self.ttc_mode, str):
            self.ttc_mode = TTCMode[self.ttc_mode]

        if isinstance(self.attack_surface, dict):
            self.attack_surface = AttackSurfaceSettings(**self.attack_surface)
