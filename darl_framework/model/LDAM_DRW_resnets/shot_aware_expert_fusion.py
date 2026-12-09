import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.shot_groups import NUM_SHOT_GROUPS, build_class_group


class ShotAwareExpertFusion(nn.Module):
    """Fuse expert logits with parameters shared by many/medium/few classes."""

    def __init__(
        self,
        cls_num_list,
        num_experts,
        use_bias=False,
        use_temperature=False,
        bias_max=2.0,
        temperature_min=0.7,
        temperature_max=1.5,
    ):
        super().__init__()
        if cls_num_list is None:
            raise ValueError("ShotAwareExpertFusion requires cls_num_list")
        if int(num_experts) <= 0:
            raise ValueError("num_experts must be positive")
        if not 0 < float(temperature_min) <= 1.0 <= float(temperature_max):
            raise ValueError("temperature bounds must satisfy 0 < min <= 1 <= max")

        self.num_experts = int(num_experts)
        self.num_classes = len(cls_num_list)
        self.use_bias = bool(use_bias)
        self.use_temperature = bool(use_temperature)
        self.bias_max = float(bias_max)
        self.temperature_min = float(temperature_min)
        self.temperature_max = float(temperature_max)

        self.fusion_logits = nn.Parameter(
            torch.zeros(NUM_SHOT_GROUPS, self.num_experts)
        )
        if self.use_bias:
            self.raw_group_bias = nn.Parameter(torch.zeros(NUM_SHOT_GROUPS))
        else:
            self.register_parameter("raw_group_bias", None)
        if self.use_temperature:
            self.log_temperature = nn.Parameter(
                torch.zeros(NUM_SHOT_GROUPS, self.num_experts)
            )
        else:
            self.register_parameter("log_temperature", None)

        self.register_buffer("class_group", build_class_group(cls_num_list))

    def fusion_weight(self):
        return F.softmax(self.fusion_logits, dim=1)

    def group_bias(self):
        if self.raw_group_bias is None:
            return self.fusion_logits.new_zeros(NUM_SHOT_GROUPS)
        return self.bias_max * torch.tanh(self.raw_group_bias)

    def temperature(self):
        if self.log_temperature is None:
            return self.fusion_logits.new_ones(
                NUM_SHOT_GROUPS, self.num_experts
            )
        return torch.exp(self.log_temperature).clamp(
            self.temperature_min, self.temperature_max
        )

    def forward(self, expert_logits):
        if expert_logits.ndim != 3:
            raise ValueError(
                f"expert_logits must have shape [B,E,C], got {tuple(expert_logits.shape)}"
            )
        if expert_logits.shape[1] != self.num_experts:
            raise ValueError(
                f"expected {self.num_experts} experts, got {expert_logits.shape[1]}"
            )
        if expert_logits.shape[2] != self.num_classes:
            raise ValueError(
                f"expected {self.num_classes} classes, got {expert_logits.shape[2]}"
            )

        fusion_weight = self.fusion_weight()
        temperature = self.temperature()
        group_bias = self.group_bias()
        class_weight = fusion_weight[self.class_group]
        class_temperature = temperature[self.class_group]
        scaled = expert_logits / class_temperature.t().unsqueeze(0)
        output = (scaled * class_weight.t().unsqueeze(0)).sum(dim=1)
        return output + group_bias[self.class_group].unsqueeze(0)

    def regularization(
        self,
        anchor_weight=0.0,
        bias_weight=0.0,
        temperature_weight=0.0,
    ):
        uniform = torch.full_like(
            self.fusion_logits, 1.0 / float(self.num_experts)
        )
        loss = float(anchor_weight) * (
            self.fusion_weight() - uniform
        ).pow(2).mean()
        if self.raw_group_bias is not None:
            loss = loss + float(bias_weight) * self.group_bias().pow(2).mean()
        if self.log_temperature is not None:
            loss = loss + float(temperature_weight) * self.log_temperature.pow(2).mean()
        return loss

    def diagnostics(self):
        return {
            "fusion_weight": self.fusion_weight().detach(),
            "fusion_bias": self.group_bias().detach(),
            "fusion_temperature": self.temperature().detach(),
        }
