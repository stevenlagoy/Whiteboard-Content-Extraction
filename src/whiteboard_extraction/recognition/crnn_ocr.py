"""Train a CRNN to recognize text in word images with CTC.

Word images use a fixed height and aspect-preserving variable width. Width is the CTC time axis,
so preserving it retains sequence length; a fixed width would force every word into the same
number of time steps. Text mirroring is not used because it changes the target transcription.
"""

from albumentations.core.composition import TransformsSeqType
from functools import partial
from itertools import pairwise
from pathlib import Path
from PIL import Image
from sklearn.pipeline import Pipeline
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.transforms import RandomAffine, RandomPerspective
from typing import cast
import albumentations as A
import cv2
import math
import matplotlib.pyplot as plt
import numpy as np
import os
import string
import torch

IMAGE_HEIGHT = 48
BATCH_SIZE = 32
CHARACTER_VOCABULARY = string.ascii_letters + string.digits + string.punctuation + " "
CTC_BLANK = 0
UNKNOWN_INDEX = 1
CHAR_TO_INDEX = {
    character: index + 2
    for index, character in enumerate(CHARACTER_VOCABULARY)
}
INDEX_TO_CHAR = {index: character for character, index in CHAR_TO_INDEX.items()}
NUM_CLASSES = len(CHARACTER_VOCABULARY) + 2
DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "raw"
    / "ICDAR"
    / "Challenge2_Test_Task3_Images"
)


class OCRDataset(Dataset):
    """Word images and labels, resized to a fixed height while preserving width."""

    def __init__(self, images: list[np.ndarray], labels: list[str]):
        if len(images) != len(labels):
            raise ValueError("The number of images must match the number of labels.")
        if not images:
            raise ValueError("At least one image is required to build a dataset.")
        self.images = images
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        rgba = Image.fromarray(self.images[index]).convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        grayscale = background.convert("L")
        width = max(1, round(grayscale.width * IMAGE_HEIGHT / grayscale.height))
        resized = grayscale.resize(
            (width, IMAGE_HEIGHT),
            Image.Resampling.BILINEAR,
        )
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
        return torch.from_numpy(pixels).unsqueeze(0), self.labels[index]


def load_IDCAR(
    path: Path = DEFAULT_DATA_PATH,
) -> tuple[list[np.ndarray], list[str]]:
    files = [file for file in os.listdir(path) if (path / file).is_file()]
    image_files = [file for file in files if file.endswith(".png")]
    ground_truth = next(
        (file for file in files if file.endswith("GT.txt")),
        None,
    )
    if ground_truth is None:
        raise FileNotFoundError(f"No ICDAR ground-truth file found in {path}.")

    images: dict[str, np.ndarray] = {}
    for image_file in image_files:
        with Image.open(path / image_file) as image:
            images[image_file] = np.asarray(image)

    ordered_images = []
    labels = []
    with open(path / ground_truth, "r", encoding="utf-8") as file:
        for line in file:
            image_name, label = line.rstrip("\n").split(",", 1)
            if image_name not in images:
                raise KeyError(
                    f"Ground-truth image {image_name!r} has no matching image file."
                )
            ordered_images.append(images[image_name])
            labels.append(label.strip('" \r'))
    return ordered_images, labels


def build_dataset(images: list[np.ndarray], labels: list[str]) -> OCRDataset:
    return OCRDataset(images, labels)


_OCR_TRANSFORMS = cast(
    TransformsSeqType,
    [
        A.Affine(
            rotate=(-5, 5),
            translate_percent=(-0.03, 0.03),
            scale=(0.90, 1.10),
            border_mode=cv2.BORDER_CONSTANT,
            fill=255,
            p=0.8,
        ),
        A.Perspective(
            scale=(0.05, 0.15),
            border_mode=cv2.BORDER_CONSTANT,
            fill=255,
            p=0.4,
        ),
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5,
        ),
        A.GaussianBlur(
            blur_limit=(3, 5),
            p=0.5,
        ),
        A.ImageCompression(
            quality_range=(50, 95),
            p=0.5,
        ),
        A.RandomShadow(
            shadow_roi=(0, 0, 1, 1),
            num_shadows_limit=(1, 2),
            shadow_dimension=4,
            shadow_intensity_range=(0.2, 0.5),
            p=0.5,
        ),
        A.RandomSunFlare(
            flare_roi=(0.1, 0.1, 0.9, 0.9),
            src_radius=250,
            src_color=(255, 255, 255),
            num_flare_circles_range=(1, 1),
            method="physics_based",
            p=0.4,
        ),
        # Single-channel normalization matching your (B, 1, H, W) batch
        A.Normalize(mean=(0.5,), std=(0.5,)),
        A.ToTensorV2(),
    ],
)

OCR_AUGMENTATION = A.Compose(_OCR_TRANSFORMS)


def _apply_ocr_augmentation(image: torch.Tensor) -> torch.Tensor:
    # Convert (1, H, W) tensor -> (H, W, 3) uint8 numpy array for Albumentations
    is_float = image.is_floating_point()
    img_np = image.squeeze(0).cpu().numpy()
    if is_float:
        img_np = (np.clip(img_np, 0.0, 1.0) * 255).astype(np.uint8)
    else:
        img_np = img_np.astype(np.uint8)

    # RandomShadow & RandomSunFlare require 3 channels (H, W, 3)
    img_rgb = np.repeat(img_np[:, :, None], 3, axis=2)

    augmented: torch.Tensor = OCR_AUGMENTATION(image=img_rgb)["image"]

    # Collapse back to 1 channel (1, H, W) and match original dtype if needed
    out = augmented[:1, :, :]
    return out if is_float else out.to(image.dtype)


def _collate_ocr_batch(
    samples: list[tuple[torch.Tensor, str]],
    augment: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    images, labels = zip(*samples)
    if augment:
        images = tuple(_apply_ocr_augmentation(image) for image in images)

    widths = torch.tensor([image.shape[-1] for image in images], dtype=torch.long)
    padded_width = math.ceil(int(widths.max()) / 4) * 4
    batch = torch.ones(
        (len(images), 1, IMAGE_HEIGHT, padded_width),
        dtype=images[0].dtype,
    )
    for index, image in enumerate(images):
        batch[index, :, :, : image.shape[-1]] = image
    return batch, widths, list(labels)


def train_val_test_split(
    dataset: OCRDataset,
    splits: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> tuple[DataLoader, DataLoader, DataLoader]:
    if any(split < 0 for split in splits) or not math.isclose(sum(splits), 1.0):
        raise ValueError("Split proportions must be non-negative and sum to 1.")

    sample_count = len(dataset)
    train_size = int(sample_count * splits[0])
    val_size = int(sample_count * splits[1])
    test_size = sample_count - train_size - val_size
    if train_size == 0 or val_size == 0:
        raise ValueError("The training and validation splits must both be non-empty.")

    train_set, val_set, test_set = random_split(
        dataset,
        (train_size, val_size, test_size),
        generator=torch.Generator().manual_seed(42),
    )
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
        collate_fn=partial(_collate_ocr_batch, augment=True),
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        collate_fn=_collate_ocr_batch,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=BATCH_SIZE,
        collate_fn=_collate_ocr_batch,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def _make_clean_evaluation_loader(loader: DataLoader) -> DataLoader:
    return DataLoader(
        loader.dataset,
        batch_size=loader.batch_size or BATCH_SIZE,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        collate_fn=partial(_collate_ocr_batch, augment=False),
    )


def _separable_convolution(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            padding=1,
            groups=in_channels,
            bias=False,
        ),
        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
    )


class SeparableResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_size: tuple[int, int],
    ):
        super().__init__()
        self.convolutions = nn.Sequential(
            _separable_convolution(in_channels, out_channels),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            _separable_convolution(out_channels, out_channels),
            nn.BatchNorm2d(out_channels),
        )
        self.pool = nn.MaxPool2d(
            kernel_size=pool_size,
            stride=pool_size,
            ceil_mode=True,
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=pool_size,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.pool(self.convolutions(inputs)) + self.shortcut(inputs))


class CRNN(nn.Module):
    """Separable residual CNN followed by a bidirectional LSTM and CTC output."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            SeparableResidualBlock(1, 32, (2, 2)),
            SeparableResidualBlock(32, 64, (2, 2)),
            SeparableResidualBlock(64, 128, (2, 1)),
        )
        self.recurrent = nn.ModuleList(
            (
                nn.LSTM(
                    input_size=128 * (IMAGE_HEIGHT // 8),
                    hidden_size=128,
                    bidirectional=True,
                    batch_first=True,
                ),
                nn.LSTM(
                    input_size=256,
                    hidden_size=128,
                    bidirectional=True,
                    batch_first=True,
                ),
            )
        )
        self.recurrent_dropout = nn.Dropout(0.2)
        self.dropout = nn.Dropout(0.4)
        self.classifier = nn.Linear(256, NUM_CLASSES)

    @staticmethod
    def output_lengths(widths: torch.Tensor) -> torch.Tensor:
        return torch.div(widths + 3, 4, rounding_mode="floor")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        sequence = features.permute(0, 3, 1, 2).contiguous().flatten(start_dim=2)
        for index, recurrent_layer in enumerate(self.recurrent):
            sequence, _ = recurrent_layer(sequence)
            if index < len(self.recurrent) - 1:
                sequence = self.recurrent_dropout(sequence)
        return F.log_softmax(self.classifier(self.dropout(sequence)), dim=-1)


def build_CNN() -> CRNN:
    return CRNN()


def _encode_label(label: str) -> list[int]:
    return [CHAR_TO_INDEX.get(character, UNKNOWN_INDEX) for character in label]


def _edit_distance(prediction: list[int], reference: list[int]) -> int:
    previous = list(range(len(reference) + 1))
    for row, predicted_character in enumerate(prediction, start=1):
        current = [row]
        for column, reference_character in enumerate(reference, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1]
                    + (predicted_character != reference_character),
                )
            )
        previous = current
    return previous[-1]


def _greedy_decode(
    log_probabilities: torch.Tensor,
    input_lengths: torch.Tensor,
) -> list[list[int]]:
    frame_predictions = log_probabilities.argmax(dim=-1).detach().cpu()
    decoded = []
    for prediction, length in zip(frame_predictions, input_lengths):
        sequence = []
        previous = CTC_BLANK
        for index in prediction[: int(length)].tolist():
            if index != CTC_BLANK and index != previous:
                sequence.append(index)
            previous = index
        decoded.append(sequence)
    return decoded


def _log_add(a: float, b: float) -> float:
    """Stable log-space addition."""
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def _beam_search_decode(
    log_probabilities: torch.Tensor,
    input_lengths: torch.Tensor,
    beam_size: int = 10,
) -> list[list[int]]:
    """Decode CTC output using prefix beam search."""
    frame_predictions = log_probabilities.detach().cpu()
    decoded = []

    for prediction, length in zip(frame_predictions, input_lengths):
        # Each prefix stores (probability ending in blank, probability
        # ending in a non-blank character), in log space.
        beams = {(): (0.0, float("-inf"))}

        for frame in prediction[:int(length)].tolist():
            next_beams: dict[tuple[int, ...], tuple[float, float]] = {}

            def update(
                prefix: tuple[int, ...],
                blank_score: float = float("-inf"),
                nonblank_score: float = float("-inf"),
            ) -> None:
                old_blank, old_nonblank = next_beams.get(
                    prefix, (float("-inf"), float("-inf"))
                )
                next_beams[prefix] = (
                    _log_add(old_blank, blank_score),
                    _log_add(old_nonblank, nonblank_score),
                )

            for prefix, (pb, pnb) in beams.items():
                total = _log_add(pb, pnb)

                # Transition to blank: prefix remains unchanged.
                update(
                    prefix,
                    blank_score=total + frame[CTC_BLANK],
                )

                for character in range(NUM_CLASSES):
                    if character == CTC_BLANK:
                        continue

                    character_score = frame[character]

                    if prefix and character == prefix[-1]:
                        # Repeating a character without an intervening
                        # blank does not extend the collapsed prefix.
                        update(
                            prefix,
                            nonblank_score=pnb + character_score,
                        )

                        # A repeated character after a blank does extend it.
                        extended = prefix + (character,)
                        update(
                            extended,
                            nonblank_score=pb + character_score,
                        )
                    else:
                        # A different character extends the prefix.
                        extended = prefix + (character,)
                        update(
                            extended,
                            nonblank_score=total + character_score,
                        )

            # Retain only the highest-scoring prefixes.
            beams = dict(
                sorted(
                    next_beams.items(),
                    key=lambda item: _log_add(*item[1]),
                    reverse=True,
                )[:beam_size]
            )

        # Select the best remaining prefix.
        best_prefix = max(
            beams,
            key=lambda prefix: _log_add(*beams[prefix]), # type: ignore
        )
        decoded.append(list(best_prefix))

    return decoded


def _prepare_targets(
    labels: list[str],
    widths: torch.Tensor,
    model: CRNN,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[list[int]]]:
    encoded_labels = [_encode_label(label) for label in labels]
    input_lengths = model.output_lengths(widths)
    target_lengths = torch.tensor(
        [len(label) for label in encoded_labels],
        dtype=torch.long,
    )
    for label, encoded, input_length in zip(labels, encoded_labels, input_lengths):
        minimum_steps = len(encoded) + sum(
            left == right for left, right in pairwise(encoded)
        )
        if input_length.item() < minimum_steps:
            raise ValueError(
                f"Image for {label!r} provides {input_length.item()} CTC steps; "
                f"at least {minimum_steps} are required."
            )
    flat_targets = [index for label in encoded_labels for index in label]
    targets = torch.tensor(flat_targets, dtype=torch.long, device=device)
    return targets, target_lengths, input_lengths, encoded_labels


def _run_epoch(
    model: CRNN,
    loader: DataLoader,
    loss_function: nn.CTCLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    sample_count = 0
    character_correct = 0
    character_count = 0
    word_correct = 0
    total_words = 0
    progress_interval = max(1, len(loader) // 10)

    with torch.set_grad_enabled(training):
        for batch_index, (images, widths, labels) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            targets, target_lengths, input_lengths, encoded_labels = _prepare_targets(
                labels,
                widths,
                model,
                device,
            )
            if training:
                optimizer.zero_grad(set_to_none=True)

            log_probabilities = model(images)
            loss = loss_function(
                log_probabilities.transpose(0, 1),
                targets,
                input_lengths,
                target_lengths,
            )
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            predictions = _beam_search_decode(
                log_probabilities,
                input_lengths,
                beam_size=10,
            )
            for prediction, reference in zip(predictions, encoded_labels):
                character_correct += max(
                    len(reference) - _edit_distance(prediction, reference),
                    0,
                )
                character_count += len(reference)
                word_correct += prediction == reference
                total_words += 1
            batch_size = len(labels)
            loss_sum += loss.detach().item() * batch_size
            sample_count += batch_size

            if batch_index % progress_interval == 0 or batch_index == len(loader):
                print(
                    f"\r  batch {batch_index}/{len(loader)} "
                    f"loss {loss.detach().item():.4f}",
                    end="",
                    flush=True,
                )

    if sample_count == 0:
        raise ValueError("Cannot train or validate on an empty data loader.")
    if len(loader):
        print()
    return {
        "loss": loss_sum / sample_count,
        "cla": character_correct / character_count if character_count else 0.0,
        "wla": word_correct / total_words if total_words else 0.0,
    }


def _resolve_device(device: str | torch.device) -> torch.device:
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but this PyTorch installation cannot access CUDA. "
            "Install the native Windows CUDA wheel with "
            "`python -m pip install --force-reinstall --index-url "
            "https://download.pytorch.org/whl/cu128 torch torchvision`."
        )
    if selected.type == "cuda":
        print(f"Training on {torch.cuda.get_device_name(selected)}")
    else:
        print(f"Training on {selected}")
    return selected


def apply_model(
    model: CRNN,
    train: DataLoader,
    val: DataLoader,
    epochs: int = 100,
    allow_early_stop: bool = True,
    early_stop_patience: int = 15,
    device: str | torch.device = "cuda",
    checkpoint_path: Path | str = Path("best_model.pt"),
) -> dict[str, list[float]]:
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if len(train) == 0 or len(val) == 0:
        raise ValueError("Training and validation data loaders must not be empty.")

    selected_device = _resolve_device(device)
    checkpoint_path = Path(checkpoint_path)
    model.to(selected_device)
    train_evaluation = _make_clean_evaluation_loader(train)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
        min_lr=3e-7,
    )
    loss_function = nn.CTCLoss(blank=CTC_BLANK)
    history = {
        "loss": [],
        "train_eval_loss": [],
        "val_loss": [],
        "cla": [],
        "val_cla": [],
        "wla": [],
        "val_wla": [],
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_weights = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        training_metrics = _run_epoch(
            model,
            train,
            loss_function,
            selected_device,
            optimizer,
        )
        train_evaluation_metrics = _run_epoch(
            model,
            train_evaluation,
            loss_function,
            selected_device,
        )
        validation_metrics = _run_epoch(model, val, loss_function, selected_device)
        history["loss"].append(training_metrics["loss"])
        history["train_eval_loss"].append(train_evaluation_metrics["loss"])
        history["cla"].append(train_evaluation_metrics["cla"])
        history["wla"].append(train_evaluation_metrics["wla"])
        for metric, value in validation_metrics.items():
            history[f"val_{metric}"].append(value)

        validation_loss = validation_metrics["loss"]
        scheduler.step(validation_loss)
        print(
            f"  loss {training_metrics['loss']:.4f} - "
            f"train_eval_loss {train_evaluation_metrics['loss']:.4f} - "
            f"val_loss {validation_loss:.4f} - "
            f"cla {train_evaluation_metrics['cla']:.4f} - "
            f"val_cla {validation_metrics['cla']:.4f} - "
            f"wla {train_evaluation_metrics['wla']:.4f} - "
            f"val_wla {validation_metrics['wla']:.4f}"
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            epochs_without_improvement = 0
            best_weights = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            torch.save(
                {
                    "model_state_dict": best_weights,
                    "character_vocabulary": CHARACTER_VOCABULARY,
                    "image_height": IMAGE_HEIGHT,
                    "epoch": epoch,
                    "val_loss": validation_loss,
                    "model_parameters": sum(
                        parameter.numel() for parameter in model.parameters()
                    ),
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if allow_early_stop and epochs_without_improvement >= early_stop_patience:
            print("Early stopping: validation loss did not improve.")
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    epoch_numbers = range(1, len(history["loss"]) + 1)
    figure, (loss_axis, accuracy_axis) = plt.subplots(2, 1, figsize=(8, 8))
    loss_axis.plot(epoch_numbers, history["loss"], label="Augmented training loss")
    loss_axis.plot(
        epoch_numbers,
        history["train_eval_loss"],
        label="Clean training loss",
    )
    loss_axis.plot(epoch_numbers, history["val_loss"], label="Validation loss")
    accuracy_axis.plot(epoch_numbers, history["cla"], label="Training CLA")
    accuracy_axis.plot(epoch_numbers, history["val_cla"], label="Validation CLA")
    accuracy_axis.plot(epoch_numbers, history["wla"], label="Training WLA")
    accuracy_axis.plot(epoch_numbers, history["val_wla"], label="Validation WLA")
    loss_axis.set_ylabel("CTC loss")
    accuracy_axis.set_ylabel("Accuracy")
    accuracy_axis.set_xlabel("Epochs")
    loss_axis.legend()
    accuracy_axis.legend()
    loss_axis.grid(True)
    accuracy_axis.grid(True)
    figure.tight_layout()
    plt.show()
    return history


def main() -> None:
    device = _resolve_device("cuda")
    images, labels = load_IDCAR()
    dataset = build_dataset(images, labels)
    train, val, test = train_val_test_split(dataset)
    model = build_CNN()
    apply_model(model, train, val, device=device, epochs=300)
    test_metrics = _run_epoch(model, test, nn.CTCLoss(blank=CTC_BLANK), device)
    print(
        "Held-out split: "
        f"loss {test_metrics['loss']:.4f} - "
        f"cla {test_metrics['cla']:.4f} - "
        f"wla {test_metrics['wla']:.4f}"
    )


if __name__ == "__main__":
    main()
