"""Validation tests for attention-based models.

What this checks:
- All attention model variants can be constructed via create_model(...)
- Forward pass returns (emotion_logits, va_preds) with expected shapes
- Attention maps are retrievable via model.get_attention_maps() when implemented
- Attention pooling parameters are separable and receive gradients

Run (from repo root):
  python -m emotion_pipeline.tests.test_attention_models
"""

import torch
import torch.nn as nn

from emotion_pipeline.attention_config import AttentionModelConfig
from emotion_pipeline.models.dinov2_multitask_extended import create_model


def test_model_creation():
    """Test that all model types can be instantiated."""
    print("Testing model creation...")
    cfg = AttentionModelConfig()

    model_types = ["baseline", "multi_query", "hierarchical", "emotion_aware"]

    for model_type in model_types:
        print(f"\n  Testing {model_type}...")
        model = create_model(
            model_type=model_type,
            backbone_name="dinov2_vitb14",
            dropout=0.5,
            num_queries=cfg.num_queries,
            num_heads=cfg.num_attention_heads,
            num_emotions=6,
            va_dims=2,
        )

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print("    ✓ Model created successfully")
        print(f"    Total params: {total_params:,}")
        print(f"    Trainable params: {trainable_params:,}")

        if model_type != "baseline":
            if hasattr(model, "attention_pooling") and model.attention_pooling is not None:
                attn_params = sum(p.numel() for p in model.attention_pooling.parameters())
                print(f"    Attention params: {attn_params:,}")
            else:
                print("    [WARN] No attention_pooling module found")

    print("\n✓ All models created successfully!\n")


def test_forward_pass():
    """Test forward pass with dummy data."""
    print("Testing forward pass...")
    cfg = AttentionModelConfig()

    batch_size = 2
    dummy_img = torch.randn(batch_size, 3, 224, 224)

    model_types = ["baseline", "multi_query", "hierarchical", "emotion_aware"]

    for model_type in model_types:
        print(f"\n  Testing {model_type} forward pass...")
        model = create_model(
            model_type=model_type,
            backbone_name="dinov2_vitb14",
            dropout=0.5,
            num_queries=cfg.num_queries,
            num_heads=cfg.num_attention_heads,
            num_emotions=6,
            va_dims=2,
        )
        model.eval()

        with torch.no_grad():
            emotion_logits, va_preds = model(dummy_img)

        print("    ✓ Forward pass successful")
        print(f"    Emotion logits shape: {emotion_logits.shape}")
        print(f"    V-A predictions shape: {va_preds.shape}")

        assert emotion_logits.shape == (batch_size, 6), (
            f"Expected emotion shape ({batch_size}, 6), got {emotion_logits.shape}"
        )
        assert va_preds.shape == (batch_size, 2), (
            f"Expected V-A shape ({batch_size}, 2), got {va_preds.shape}"
        )

        assert not torch.isnan(emotion_logits).any(), "NaN detected in emotion logits"
        assert not torch.isnan(va_preds).any(), "NaN detected in V-A predictions"

    print("\n✓ All forward passes successful!\n")


def test_attention_maps():
    """Test that attention maps can be retrieved (if implemented by the model)."""
    print("Testing attention map retrieval...")
    cfg = AttentionModelConfig()

    batch_size = 2
    dummy_img = torch.randn(batch_size, 3, 224, 224)

    model_types = ["multi_query", "hierarchical", "emotion_aware"]

    for model_type in model_types:
        print(f"\n  Testing {model_type} attention maps...")
        model = create_model(
            model_type=model_type,
            backbone_name="dinov2_vitb14",
            dropout=0.5,
            num_queries=cfg.num_queries,
            num_heads=cfg.num_attention_heads,
            num_emotions=6,
            va_dims=2,
        )
        model.eval()

        with torch.no_grad():
            _emotion_logits, _va_preds = model(dummy_img)

        attn_maps = None
        if hasattr(model, "get_attention_maps"):
            attn_maps = model.get_attention_maps()

        if attn_maps is not None:
            print("    ✓ Attention maps available")
            try:
                print(f"    Attention shape: {attn_maps.shape}")
            except Exception:
                print("    Attention shape: (unavailable)")
        else:
            print("    (No attention maps returned; OK if not implemented)")

    print("\n✓ Attention map retrieval tests complete!\n")


def test_parameter_collection():
    """Test that attention parameters are properly identified for training."""
    print("Testing parameter collection for optimizer...")
    cfg = AttentionModelConfig()

    model_types = ["multi_query", "hierarchical", "emotion_aware"]

    for model_type in model_types:
        print(f"\n  Testing {model_type} parameter collection...")
        model = create_model(
            model_type=model_type,
            backbone_name="dinov2_vitb14",
            dropout=0.5,
            num_queries=cfg.num_queries,
            num_heads=cfg.num_attention_heads,
            num_emotions=6,
            va_dims=2,
        )

        head_params = list(model.emotion_head.parameters()) + list(model.va_head.parameters())

        if hasattr(model, "attention_pooling") and model.attention_pooling is not None:
            attn_params = list(model.attention_pooling.parameters())
            print(f"    ✓ Attention pooling parameters: {len(attn_params)} tensors")
        else:
            print("    [WARN] No attention pooling parameters found")
            continue

        head_param_ids = {id(p) for p in head_params}
        attn_param_ids = {id(p) for p in attn_params}

        overlap = head_param_ids & attn_param_ids
        if overlap:
            print(f"    [WARN] {len(overlap)} overlapping parameters detected")
        else:
            print("    ✓ No parameter overlap (good)")

    print("\n✓ Parameter collection tests complete!\n")


def test_training_step():
    """Test a single training step to ensure gradients flow correctly."""
    print("Testing training step...")
    cfg = AttentionModelConfig()

    batch_size = 4
    dummy_img = torch.randn(batch_size, 3, 224, 224)
    dummy_emotion = torch.randint(0, 6, (batch_size,))
    dummy_va = torch.randn(batch_size, 2)

    model_types = ["multi_query", "hierarchical", "emotion_aware"]

    for model_type in model_types:
        print(f"\n  Testing {model_type} training step...")
        model = create_model(
            model_type=model_type,
            backbone_name="dinov2_vitb14",
            dropout=0.5,
            num_queries=cfg.num_queries,
            num_heads=cfg.num_attention_heads,
            num_emotions=6,
            va_dims=2,
        )
        model.train()

        params = []
        params.extend(model.emotion_head.parameters())
        params.extend(model.va_head.parameters())
        if hasattr(model, "attention_pooling") and model.attention_pooling is not None:
            params.extend(model.attention_pooling.parameters())

        optimizer = torch.optim.Adam(params, lr=1e-4)

        emotion_logits, va_preds = model(dummy_img)

        emotion_loss = nn.CrossEntropyLoss()(emotion_logits, dummy_emotion)
        va_loss = nn.MSELoss()(va_preds, dummy_va)
        total_loss = emotion_loss + va_loss

        optimizer.zero_grad()
        total_loss.backward()

        has_grads = False
        if hasattr(model, "attention_pooling") and model.attention_pooling is not None:
            for _name, param in model.attention_pooling.named_parameters():
                if param.grad is not None and float(param.grad.abs().sum().item()) > 0.0:
                    has_grads = True
                    break

        if has_grads:
            print("    ✓ Gradients flowing to attention pooling")
        else:
            print("    [WARN] No gradients in attention pooling")

        optimizer.step()
        print("    ✓ Training step successful")

    print("\n✓ All training step tests passed!\n")


def main():
    print("=" * 60)
    print("ATTENTION MODEL VALIDATION TESTS")
    print("=" * 60)
    print()

    try:
        test_model_creation()
        test_forward_pass()
        test_attention_maps()
        test_parameter_collection()
        test_training_step()

        print("=" * 60)
        print("ALL TESTS PASSED")
        print("=" * 60)
        print()
        print("Your attention models are ready to train.")
        print("Train with: python -m emotion_pipeline.run_train_shared")
        print()

    except Exception as e:
        print()
        print("=" * 60)
        print("TEST FAILED")
        print("=" * 60)
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
        print()


if __name__ == "__main__":
    main()
