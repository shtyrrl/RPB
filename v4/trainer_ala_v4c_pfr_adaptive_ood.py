"""Independent V4-C-PFR trainer with adaptive auxiliary OOD selection."""

import torch

from utils import MetricTracker

from v4.prototype_repulsion_adaptive_ood_utils import (
    VALID_OOD_SELECTION_MODES,
    prototype_repulsion_adaptive_loss,
)
from v4.prototype_repulsion_hard_ood_utils import prototype_anchor_loss
from v4.trainer_ala_v4c_pfr_hard_ood import ALAV4CPFRHardOODTrainer


class ALAV4CPFRAdaptiveOODTrainer(ALAV4CPFRHardOODTrainer):
    """Hard-contract PFR with all, fixed, or loss-mass sample selection."""

    ADAPTIVE_STATE_VERSION = 1
    EXTRA_METRIC_KEYS = (
        "prototype_ood_selection_mode_code",
        "prototype_ood_selected_ratio",
        "prototype_ood_selected_count",
        "prototype_ood_selected_loss_mass",
        "prototype_ood_loss_mass_target",
        "prototype_ood_constraint_min_hit_rate",
        "prototype_ood_constraint_max_hit_rate",
        "prototype_ood_constraint_conflict_rate",
        "prototype_ood_zero_loss_rate",
    )

    def __init__(
        self,
        *args,
        prototype_ood_selection_mode="loss_mass",
        prototype_adaptive_loss_mass=0.8,
        prototype_adaptive_min_ratio=0.1,
        prototype_adaptive_max_ratio=0.6,
        prototype_hard_mining=True,
        prototype_hard_topk_ratio=0.25,
        prototype_hard_min_count=16,
        **kwargs,
    ):
        # Set these before the superclass can restore trainer state.
        self.prototype_ood_selection_mode = str(
            prototype_ood_selection_mode
        ).lower()
        self.prototype_adaptive_loss_mass = float(prototype_adaptive_loss_mass)
        self.prototype_adaptive_min_ratio = float(prototype_adaptive_min_ratio)
        self.prototype_adaptive_max_ratio = float(prototype_adaptive_max_ratio)
        self._adaptive_batch_selected_ratios = []
        self._validate_adaptive_config()

        super().__init__(
            *args,
            prototype_hard_mining=self.prototype_ood_selection_mode != "all",
            prototype_hard_topk_ratio=prototype_hard_topk_ratio,
            prototype_hard_min_count=prototype_hard_min_count,
            **kwargs,
        )

        original_keys = list(self.train_metrics._data.index)
        self.train_metrics = MetricTracker(
            *(
                original_keys
                + [key for key in self.EXTRA_METRIC_KEYS if key not in original_keys]
            ),
            writer=self.writer,
        )
        self.logger.info(
            "V4-C-PFR adaptive selection=%s fixed_ratio=%.3f "
            "loss_mass=%.3f ratio_bounds=%.3f-%.3f min_count=%d",
            self.prototype_ood_selection_mode,
            self.prototype_hard_topk_ratio,
            self.prototype_adaptive_loss_mass,
            self.prototype_adaptive_min_ratio,
            self.prototype_adaptive_max_ratio,
            self.prototype_hard_min_count,
        )

    def _validate_adaptive_config(self):
        if self.prototype_ood_selection_mode not in VALID_OOD_SELECTION_MODES:
            raise ValueError(
                "prototype_ood_selection_mode must be one of "
                f"{sorted(VALID_OOD_SELECTION_MODES)}"
            )
        if not 0.0 < self.prototype_adaptive_loss_mass <= 1.0:
            raise ValueError("prototype_adaptive_loss_mass must be in (0, 1]")
        if not (
            0.0
            <= self.prototype_adaptive_min_ratio
            <= self.prototype_adaptive_max_ratio
            <= 1.0
        ):
            raise ValueError(
                "adaptive ratios must satisfy 0 <= min <= max <= 1"
            )

    @staticmethod
    def _empty_pfr_stats():
        stats = ALAV4CPFRHardOODTrainer._empty_pfr_stats()
        stats.update(
            {
                "ood_selection_mode_code": 0.0,
                "ood_selected_loss_mass": 0.0,
                "ood_loss_mass_target": 0.0,
                "ood_constraint_min_hit_rate": 0.0,
                "ood_constraint_max_hit_rate": 0.0,
                "ood_constraint_conflict_rate": 0.0,
                "ood_zero_loss_rate": 0.0,
            }
        )
        return stats

    def _compute_pfr_losses(self, feat_bal, target_bal, feat_ood):
        self._ensure_feature_prototype_state(feat_ood)
        loss_feat_ood, repulsion_stats = prototype_repulsion_adaptive_loss(
            feat_ood,
            self.feature_class_prototypes,
            self.feature_prototype_initialized,
            self.feature_class_radii,
            self.feature_radius_initialized,
            self._shot_class_group,
            target_groups=self.prototype_target_groups,
            margin=self.prototype_distance_margin,
            selection_mode=self.prototype_ood_selection_mode,
            fixed_ratio=self.prototype_hard_topk_ratio,
            loss_mass_target=self.prototype_adaptive_loss_mass,
            min_ratio=self.prototype_adaptive_min_ratio,
            max_ratio=self.prototype_adaptive_max_ratio,
            min_count=self.prototype_hard_min_count,
        )
        loss_anchor, anchor_stats = prototype_anchor_loss(
            feat_bal,
            target_bal,
            self.feature_class_prototypes,
            self.feature_prototype_initialized,
        )
        self._last_pfr_stats = self._empty_pfr_stats()
        self._last_pfr_stats.update(repulsion_stats)
        self._last_pfr_stats.update(anchor_stats)

        selected_ratio = self._last_pfr_stats["ood_hard_selected_ratio"]
        self._adaptive_batch_selected_ratios.append(float(selected_ratio))
        extra_updates = {
            "prototype_ood_selection_mode_code": "ood_selection_mode_code",
            "prototype_ood_selected_ratio": "ood_hard_selected_ratio",
            "prototype_ood_selected_count": "ood_hard_selected_count",
            "prototype_ood_selected_loss_mass": "ood_selected_loss_mass",
            "prototype_ood_loss_mass_target": "ood_loss_mass_target",
            "prototype_ood_constraint_min_hit_rate": "ood_constraint_min_hit_rate",
            "prototype_ood_constraint_max_hit_rate": "ood_constraint_max_hit_rate",
            "prototype_ood_constraint_conflict_rate": "ood_constraint_conflict_rate",
            "prototype_ood_zero_loss_rate": "ood_zero_loss_rate",
        }
        for metric_key, stat_key in extra_updates.items():
            if metric_key in self.train_metrics._data.index:
                self.train_metrics.update(metric_key, self._last_pfr_stats[stat_key])
        return loss_feat_ood, loss_anchor

    def _train_epoch(self, epoch):
        self._adaptive_batch_selected_ratios = []
        log = super()._train_epoch(epoch)
        if self._adaptive_batch_selected_ratios:
            ratios = torch.tensor(
                self._adaptive_batch_selected_ratios, dtype=torch.float32
            )
            log.update(
                {
                    "prototype_ood_selected_ratio_p10": float(
                        torch.quantile(ratios, 0.10).item()
                    ),
                    "prototype_ood_selected_ratio_p50": float(
                        torch.quantile(ratios, 0.50).item()
                    ),
                    "prototype_ood_selected_ratio_p90": float(
                        torch.quantile(ratios, 0.90).item()
                    ),
                }
            )
        return log

    def _v4_trainer_state(self):
        state = super()._v4_trainer_state()
        state.update(
            {
                "adaptive_pfr_state_version": self.ADAPTIVE_STATE_VERSION,
                "prototype_ood_selection_mode": self.prototype_ood_selection_mode,
                "prototype_adaptive_loss_mass": self.prototype_adaptive_loss_mass,
                "prototype_adaptive_min_ratio": self.prototype_adaptive_min_ratio,
                "prototype_adaptive_max_ratio": self.prototype_adaptive_max_ratio,
            }
        )
        return state

    def _restore_v4_trainer_state(self, state):
        if "adaptive_pfr_state_version" not in state:
            raise ValueError(
                "adaptive PFR checkpoints cannot resume from a non-adaptive state"
            )
        if int(state["adaptive_pfr_state_version"]) != self.ADAPTIVE_STATE_VERSION:
            raise ValueError("unsupported adaptive PFR trainer state version")
        super()._restore_v4_trainer_state(state)
        checks = {
            "prototype_ood_selection_mode": self.prototype_ood_selection_mode,
            "prototype_adaptive_loss_mass": self.prototype_adaptive_loss_mass,
            "prototype_adaptive_min_ratio": self.prototype_adaptive_min_ratio,
            "prototype_adaptive_max_ratio": self.prototype_adaptive_max_ratio,
        }
        for key, current in checks.items():
            if key not in state:
                raise ValueError(f"adaptive PFR checkpoint is missing {key}")
            saved = state[key]
            matches = (
                str(saved).lower() == current
                if isinstance(current, str)
                else abs(float(saved) - float(current)) <= 1e-12
            )
            if not matches:
                raise ValueError(
                    f"adaptive PFR resume mismatch for {key}: "
                    f"checkpoint={saved} config={current}"
                )
