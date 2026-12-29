import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from datasets.factory import build_solar_dataset
from datasets.transforms import build_eval_transform, build_train_transform
from models.attention_densenet import build_attention_densenet169
from models.densenet import build_densenet169, freeze_backbone, unfreeze_top_fraction
from training.trainer import Trainer
from utils.data_loader import resolve_num_workers
from utils.seed import set_reproducible_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DenseNet-169 on solar-cell images.")
    parser.add_argument("--config", type=Path, default=Path("configs/development.yaml"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--model", choices=("baseline", "attention"), default="baseline")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the configured epoch count for a short smoke run.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override the configured DataLoader workers (Windows defaults to 0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    set_reproducible_seed(config["project"]["seed"])

    split_file = Path(config["data"].get("split_file", "data/splits/elpv.json"))
    split = json.loads(split_file.read_text(encoding="utf-8"))

    train_indices = split["train"]
    val_indices = split["val"]
    if args.limit:
        train_indices = train_indices[:args.limit]
        val_indices = val_indices[:max(1, args.limit // 4)]

    image_size = config["data"]["image_size"]
    train_dataset = build_solar_dataset(
        config["data"].get("dataset", "ELPV"),
        config["data"],
        split_indices=train_indices,
        transform=build_train_transform(image_size),
        validate_images=False,
    )
    val_dataset = build_solar_dataset(
        config["data"].get("dataset", "ELPV"),
        config["data"],
        split_indices=val_indices,
        transform=build_eval_transform(image_size),
        validate_images=False,
    )

    training_config = config["training"]
    epochs = args.epochs if args.epochs is not None else training_config["epochs"]
    if epochs < 1:
        raise ValueError("--epochs must be at least one")
    batch_size = training_config["batch_size"]
    num_workers = resolve_num_workers(config["data"]["num_workers"], args.num_workers)
    if num_workers != config["data"]["num_workers"]:
        print(
            f"Using num_workers={num_workers}; "
            f"configured value was {config['data']['num_workers']}."
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    if args.model == "attention":
        model = build_attention_densenet169(
            pretrained=config["model"]["pretrained"],
            attention_channels=config["model"]["attention_filters"],
            hidden_size=config["model"]["attention_hidden_size"],
            dropout=config["model"]["dropout"],
        )
    else:
        model = build_densenet169(
            pretrained=config["model"]["pretrained"],
            dropout=config["model"]["dropout"],
            binary_output=config["model"]["binary_output"],
        )

    if training_config["warmup_epochs"] > 0:
        freeze_backbone(model)
    else:
        unfreeze_top_fraction(model, training_config["unfrozen_fraction"])

    optimizer = torch.optim.RMSprop(
        model.parameters(),
        lr=training_config["learning_rate"],
        alpha=training_config["rmsprop_rho"],
        momentum=training_config["rmsprop_momentum"],
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        checkpoint_dir=Path(config["project"]["checkpoint_dir"]) / args.model,
        history_dir=Path(config["project"]["output_dir"]) / args.model,
        gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
        mixed_precision=training_config["mixed_precision"],
        l1_weight=config["model"]["l1_weight"],
        l2_weight=config["model"]["l2_weight"],
        device=args.device,
    )

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=trainer.device)
        trainer.model.load_state_dict(checkpoint["model_state_dict"])
        trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print(f"Resumed from {args.resume}")

    if config["training"]["lr_scheduler"]["enabled"]:
        scheduler_config = config["training"]["lr_scheduler"]
        trainer.set_scheduler(
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=scheduler_config["factor"],
                patience=scheduler_config["patience"],
            )
        )

    patience = (
        config["training"]["early_stopping"]["patience"]
        if config["training"]["early_stopping"]["enabled"]
        else None
    )
    warmup_epochs = min(training_config["warmup_epochs"], epochs)
    if warmup_epochs:
        trainer.fit(warmup_epochs, epoch_offset=0)

    finetune_epochs = epochs - warmup_epochs
    if finetune_epochs:
        unfreeze_top_fraction(model, training_config["unfrozen_fraction"])
        trainer.fit(
            finetune_epochs,
            early_stopping_patience=patience,
            epoch_offset=warmup_epochs,
        )


if __name__ == "__main__":
    main()
