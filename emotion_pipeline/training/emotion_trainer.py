from dataclasses import dataclass, field
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
from .base import BaseTrainer
from ..eval.metrics import Metrics


@dataclass
class TrainerState:
    best_val_loss: float = 1e18
    best_val_acc: float = 0.0
    best_val_f1: float = 0.0
    best_score: float = -1e18
    train_losses: list = field(default_factory=list)
    val_losses: list = field(default_factory=list)
    train_accs: list = field(default_factory=list)
    val_accs: list = field(default_factory=list)
    best_epoch: int = 0


class EmotionTrainer(BaseTrainer):
    def __init__(
        self,
        model,
        train_loader: DataLoader,
        test_loader: DataLoader,
        device: str,
        class_weights: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        checkpoint_dir: str = "checkpoints",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing
        self.state = TrainerState()
        self.num_classes = 6
        if hasattr(train_loader.dataset, "num_classes"):
            try:
                self.num_classes = int(train_loader.dataset.num_classes())
            except Exception:
                self.num_classes = 6
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _step(self, batch, train: bool, optimizer=None):
        x, y = batch[:2]
        x, y = x.to(self.device), y.to(self.device)

        if train:
            self.model.train()
        else:
            self.model.eval()

        with torch.set_grad_enabled(train):
            logits, _ = self.model(x)
            weight = self.class_weights
            if weight is not None:
                weight = weight.to(self.device)
            loss = F.cross_entropy(
                logits,
                y,
                weight=weight,
                label_smoothing=self.label_smoothing,
            )

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        return loss.item(), logits.detach(), y.detach()

    def fit(self, optimizer, epochs: int, num_classes: int | None = None, patience: int = 20, scheduler=None):
        print(f"\n{'='*80}")
        print(f"Training for {epochs} epochs | device={self.device} | early_stopping_patience={patience} | scheduler={'CosineAnnealingLR' if scheduler else 'None'}")
        print(f"{'='*80}\n")

        no_improve_count = 0

        if num_classes is None:
            num_classes = self.num_classes

        for ep in range(1, epochs + 1):
            total_train_loss = 0.0
            all_train_logits, all_train_y = [], []

            self.model.train()
            for batch in self.train_loader:
                loss, logits, y = self._step(batch, train=True, optimizer=optimizer)
                total_train_loss += loss
                all_train_logits.append(logits.cpu())
                all_train_y.append(y.cpu())

            train_logits = torch.cat(all_train_logits, dim=0)
            train_y = torch.cat(all_train_y, dim=0)
            train_acc = Metrics.accuracy(train_logits, train_y)
            train_f1 = Metrics.macro_f1(train_logits, train_y, num_classes=num_classes)
            train_loss_avg = total_train_loss / len(self.train_loader)

            val = self.evaluate(num_classes=num_classes)
            val_score = val["f1"]

            if val_score > self.state.best_score:
                self.state.best_score = val_score
                self.state.best_val_loss = val["loss"]
                self.state.best_val_acc = val["acc"]
                self.state.best_val_f1 = val["f1"]
                self.state.best_epoch = ep
                no_improve_count = 0
                best_marker = " ⭐ (best)"

                if self.checkpoint_dir is not None:
                    checkpoint_path = self.checkpoint_dir / "best_model.pt"
                    torch.save(self.model.state_dict(), checkpoint_path)
            else:
                no_improve_count += 1
                best_marker = ""

            self.state.train_losses.append(train_loss_avg)
            self.state.val_losses.append(val["loss"])
            self.state.train_accs.append(train_acc)
            self.state.val_accs.append(val["acc"])

            print(
                f"Epoch {ep:3d}/{epochs} | "
                f"Train: loss={train_loss_avg:.4f} acc={train_acc:.4f} f1={train_f1:.4f} | "
                f"Val: loss={val['loss']:.4f} acc={val['acc']:.4f} f1={val['f1']:.4f}{best_marker}"
            )

            if no_improve_count >= patience:
                print(f"\n⭐ Early stopping at epoch {ep} (score didn't improve for {patience} epochs)")
                break

            if scheduler is not None:
                scheduler.step()

        print(f"\n{'='*80}")
        print(
            "Training complete. Best score: "
            f"{self.state.best_score:.4f} (f1={self.state.best_val_f1:.4f})"
        )
        print(f"{'='*80}\n")

        if self.checkpoint_dir is not None:
            final_checkpoint = self.checkpoint_dir / "final_model.pt"
            torch.save(self.model.state_dict(), final_checkpoint)

    def evaluate(self, num_classes: int | None = None):
        if num_classes is None:
            num_classes = self.num_classes
        total_loss = 0.0
        all_logits, all_y = [], []

        for batch in self.test_loader:
            loss, logits, y = self._step(batch, train=False)
            total_loss += loss
            all_logits.append(logits.cpu())
            all_y.append(y.cpu())

        logits = torch.cat(all_logits, dim=0)
        y = torch.cat(all_y, dim=0)

        return {
            "loss": total_loss / len(self.test_loader),
            "acc": Metrics.accuracy(logits, y),
            "f1": Metrics.macro_f1(logits, y, num_classes=num_classes),
            "logits": logits,
            "y": y,
        }
