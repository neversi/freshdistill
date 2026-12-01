"""Model zoo (timm) and the teacher/student roles."""

from __future__ import annotations

import timm
import torch

from .dataset import SIZE

MODEL_IDS = {
    "mnv3_small": "mobilenetv3_small_100.lamb_in1k",  # 1.5M params
    "mnv3_large": "mobilenetv3_large_100.ra_in1k",  # 4.2M
    "effnet_b0": "efficientnet_b0.ra_in1k",  # 4.0M
    "deit_tiny": "deit_tiny_patch16_224.fb_in1k",  # 5.5M
    "effnet_b2": "efficientnet_b2.ra_in1k",  # 7.7M
    "convnext_nano": "convnext_nano.in12k_ft_in1k",  # 15M
    "convnext_t_in1k": "convnext_tiny.fb_in1k",  # 28M
    "convnext_s_in22k": "convnext_small.fb_in22k_ft_in1k",  # 50M
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",  # 22M
    "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",  # 86M
    "dinov2_vitl14": "vit_large_patch14_dinov2.lvd142m",  # 304M
}
STUDENTS = ("mnv3_small", "mnv3_large", "effnet_b0", "deit_tiny")
TEACHERS = ("convnext_t_in1k", "dinov2_vitb14")
EXTRA_TEACHERS = ("dinov2_vits14",)
BIG_TEACHERS = ("dinov2_vitl14", "convnext_s_in22k")
BIG_STUDENTS = ("effnet_b2", "convnext_nano")


def is_teacher(model: str) -> bool:
    return model in TEACHERS + EXTRA_TEACHERS + BIG_TEACHERS


def family(model: str) -> str:
    """HPO search-space family: 'teacher', 'vit_student' or 'cnn_student'."""
    return "teacher" if is_teacher(model) else "vit_student" if model == "deit_tiny" else "cnn_student"


def build_model(name: str, pretrained: bool = True) -> torch.nn.Module:
    """ImageNet-pretrained timm model with an 8-class head (DINOv2 at 224 px)."""
    extra = {"img_size": SIZE} if "dinov2" in name else {}
    return timm.create_model(MODEL_IDS[name], pretrained=pretrained, num_classes=8, **extra)
