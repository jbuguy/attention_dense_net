import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.losses import binary_cross_entropy, l1_l2_regularization
from training.metrics import calculate_metrics
from utils.logger import TrainingHistory


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        checkpoint_dir: str | Path,
        history_dir: str | Path,
        gradient_accumulation_steps: int = 1,
        mixed_precision: bool = True,
        l1_weight: float = 0.0,
        l2_weight: float = 0.0,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.use_amp = mixed_precision and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.l1_weight = l1_weight
        self.l2_weight = l2_weight
        self.history = TrainingHistory(history_dir)
        self.best_val_loss = float("inf")
        self.scheduler = None

    def set_scheduler(self, scheduler) -> None:
        self.scheduler = scheduler

    def train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        features = getattr(self.model, "features", None)
        if features is not None and not any(
            parameter.requires_grad for parameter in features.parameters()
        ):
            features.eval()
        total_loss = 0.0
        self.optimizer.zero_grad(set_to_none=True)

        progress = tqdm(self.train_loader, desc=f"Train {epoch}")
        for step, (images, targets, _) in enumerate(progress):
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(images)
                loss = binary_cross_entropy(logits, targets)
                loss = loss + l1_l2_regularization(
                    self.model,
                    self.l1_weight,
                    self.l2_weight,
                )
                accumulation_start = (
                    step // self.gradient_accumulation_steps
                ) * self.gradient_accumulation_steps
                accumulation_size = min(
                    self.gradient_accumulation_steps,
                    len(self.train_loader) - accumulation_start,
                )
                loss = loss / accumulation_size

            self.scaler.scale(loss).backward()
            if (
                (step + 1) % self.gradient_accumulation_steps == 0
                or step + 1 == len(self.train_loader)
            ):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item() * accumulation_size
            progress.set_postfix(loss=total_loss / (step + 1))

        return {"train_loss": total_loss / len(self.train_loader)}

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_labels: list[np.ndarray] = []
        all_probabilities: list[np.ndarray] = []

        for images, targets, _ in tqdm(self.val_loader, desc="Validate"):
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(images)
                loss = binary_cross_entropy(logits, targets)

            probabilities = torch.sigmoid(logits).squeeze(1).float()
            total_loss += loss.item()
            all_labels.append(targets.cpu().numpy())
            all_probabilities.append(probabilities.cpu().numpy())

        labels = np.concatenate(all_labels)
        probabilities = np.concatenate(all_probabilities)
        metrics = calculate_metrics(labels, probabilities)
        metrics["val_loss"] = total_loss / len(self.val_loader)
        return metrics

    def save_checkpoint(self, epoch: int, metrics: dict[str, float]) -> None:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
        }
        torch.save(checkpoint, self.checkpoint_dir / "last.pt")
        if metrics["val_loss"] < self.best_val_loss:
            self.best_val_loss = metrics["val_loss"]
            torch.save(checkpoint, self.checkpoint_dir / "best.pt")

    def fit(
        self,
        epochs: int,
        early_stopping_patience: int | None = None,
        epoch_offset: int = 0,
    ) -> list[dict[str, float | int]]:
        epochs_without_improvement = 0
        best_val_loss_before_checkpoint = float("inf")

        for epoch in range(epoch_offset + 1, epoch_offset + epochs + 1):
            started = time.perf_counter()
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()
            metrics = {**train_metrics, **val_metrics, "epoch": epoch}

            if self.scheduler is not None:
                self.scheduler.step(val_metrics["val_loss"])

            self.save_checkpoint(epoch, metrics)
            self.history.log(metrics)
            elapsed = time.perf_counter() - started

            print(
                f"Epoch {epoch}: "
                f"train_loss={train_metrics['train_loss']:.4f}, "
                f"val_loss={val_metrics['val_loss']:.4f}, "
                f"val_accuracy={val_metrics['accuracy']:.4f}, "
                f"time={elapsed:.1f}s"
            )

            if val_metrics["val_loss"] < best_val_loss_before_checkpoint:
                epochs_without_improvement = 0
                best_val_loss_before_checkpoint = val_metrics["val_loss"]
            else:
                epochs_without_improvement += 1
            if (
                early_stopping_patience is not None
                and epochs_without_improvement >= early_stopping_patience
            ):
                print(f"Early stopping at epoch {epoch}")
                break

        return self.history.rows
