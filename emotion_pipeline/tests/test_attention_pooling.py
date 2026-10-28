"""Test script to validate attention pooling implementation.

This validates that the attention-pooling model variants can be constructed and
run a forward pass, without needing to touch baseline training code.

Run (from repo root):
  python -m emotion_pipeline.tests.test_attention_pooling
"""

import torch

from emotion_pipeline.extended_config import ExtendedTrainConfig
from emotion_pipeline.models.dinov2_multitask_extended import create_model


def check_pooling_type(model_type: str, num_queries: int = 4, num_heads: int = 8):
    """Test a specific pooling mechanism."""
    print(f"\n{'='*60}")
    print(f"Testing: {model_type}")
    print("=" * 60)

    try:
        model = create_model(
            model_type=model_type,
            backbone_name="dinov2_vits14",
            dropout=0.3,
            use_cls_plus_patchmean=True,
            num_queries=num_queries,
            num_heads=num_heads,
        )

        print("✓ Model created successfully")
        print(f"  Model type: {model_type}")
        has_attention = hasattr(model, "attention_pooling") and model.attention_pooling is not None
        print(f"  Attention pooling module: {has_attention}")

        batch_size = 2
        x = torch.randn(batch_size, 3, 224, 224)

        with torch.no_grad():
            logits, va = model(x)

        print("✓ Forward pass successful")
        print(f"  Input shape: {x.shape}")
        print(f"  Logits shape: {logits.shape} (expected: [{batch_size}, 6])")
        print(f"  VA shape: {va.shape} (expected: [{batch_size}, 2])")

        attention = model.get_attention_maps()
        if attention is not None:
            print("✓ Attention maps available")
            print(f"  Attention shape: {attention.shape}")
        else:
            print(f"  (No attention maps for {model_type})")

        total_params = sum(p.numel() for p in model.parameters())
        attention_params = 0
        if has_attention:
            attention_params = sum(p.numel() for p in model.attention_pooling.parameters())

        print("✓ Parameter count")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Attention pooling parameters: {attention_params:,}")

        return True

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_parameter_collection():
    """Test that attention pooling parameters are collected for optimizer."""
    print(f"\n{'='*60}")
    print("Testing Parameter Collection for Optimizer")
    print("=" * 60)

    model = create_model(
        model_type="multi_query",
        backbone_name="dinov2_vits14",
        num_queries=4,
        num_heads=8,
    )

    trainable_params = list(model.emotion_head.parameters()) + list(model.va_head.parameters())
    if hasattr(model, "attention_pooling") and model.attention_pooling is not None:
        trainable_params += list(model.attention_pooling.parameters())

    print(f"✓ Collected {len(trainable_params)} parameter tensors")

    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4)
    print("✓ Optimizer created successfully")
    print(f"  Parameter groups: {len(optimizer.param_groups)}")

    return True


def test_config_loading():
    """Test that extended config loads correctly."""
    print(f"\n{'='*60}")
    print("Testing Extended Configuration Loading")
    print("=" * 60)

    cfg = ExtendedTrainConfig()

    print("✓ Extended config loaded successfully")
    print(f"  Model type: {cfg.model_type}")
    print(f"  Num queries: {cfg.num_queries}")
    print(f"  Num attention heads: {cfg.num_attention_heads}")
    print(f"  Backbone: {cfg.backbone_name}")
    print(f"  Device: {cfg.device}")

    return True


def main():
    print("\n" + "=" * 60)
    print("ATTENTION POOLING VALIDATION")
    print("=" * 60)

    all_passed = True

    all_passed &= test_config_loading()

    model_types = ["baseline", "multi_query", "hierarchical", "emotion_aware"]
    for model_type in model_types:
        all_passed &= check_pooling_type(model_type)

    all_passed &= test_parameter_collection()

    print("\n" + "=" * 60)
    if all_passed:
        print("✓ ALL TESTS PASSED")
        print("  You can now train with: python -m emotion_pipeline.run_train_shared")
    else:
        print("✗ SOME TESTS FAILED")
        print("  Please fix errors before training")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
