from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 65536, hidden_dim: int = 2048, bottleneck_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.last_layer = nn.utils.weight_norm(nn.Linear(bottleneck_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1.0)
        self.last_layer.weight_g.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        x = F.normalize(x, dim=-1)
        return self.last_layer(x)


class DINOWrapper(nn.Module):
    def __init__(self, encoder: nn.Module, out_dim: int = 65536):
        super().__init__()
        self.student_encoder = encoder
        self.student_head = DINOHead(encoder.feature_dim, out_dim=out_dim)

        self.teacher_encoder = copy.deepcopy(encoder)
        self.teacher_head = DINOHead(encoder.feature_dim, out_dim=out_dim)

        for parameter in self.teacher_encoder.parameters():
            parameter.requires_grad = False
        for parameter in self.teacher_head.parameters():
            parameter.requires_grad = False

    def forward_student(self, x: torch.Tensor) -> torch.Tensor:
        return self.student_head(self.student_encoder(x))

    def forward_teacher(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.teacher_head(self.teacher_encoder(x))

    @torch.no_grad()
    def update_teacher(self, momentum: float = 0.996) -> None:
        for student_param, teacher_param in zip(self.student_encoder.parameters(), self.teacher_encoder.parameters()):
            teacher_param.data = momentum * teacher_param.data + (1.0 - momentum) * student_param.data
        for student_param, teacher_param in zip(self.student_head.parameters(), self.teacher_head.parameters()):
            teacher_param.data = momentum * teacher_param.data + (1.0 - momentum) * student_param.data


def dino_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temp_student: float = 0.1, temp_teacher: float = 0.04) -> torch.Tensor:
    student_probs = F.log_softmax(student_logits / temp_student, dim=-1)
    teacher_probs = F.softmax(teacher_logits.detach() / temp_teacher, dim=-1)
    return -(teacher_probs * student_probs).sum(dim=-1).mean()
