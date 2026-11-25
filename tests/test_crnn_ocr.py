import numpy as np
import torch

from whiteboard_extraction.recognition.crnn_ocr import (
    IMAGE_HEIGHT,
    apply_model,
    build_CNN,
    build_dataset,
    train_val_test_split,
)


def _rgba_image(height: int, width: int, alpha: int = 255) -> np.ndarray:
    image = np.zeros((height, width, 4), dtype=np.uint8)
    image[:, :, 3] = alpha
    return image


def test_dataset_preserves_text_aspect_ratio_and_composites_transparency():
    dataset = build_dataset(
        [_rgba_image(16, 32, alpha=0), _rgba_image(32, 16)],
        ["wide", "narrow"],
    )

    wide_image, wide_label = dataset[0]
    narrow_image, narrow_label = dataset[1]

    assert wide_image.shape == (1, IMAGE_HEIGHT, 64)
    assert narrow_image.shape == (1, IMAGE_HEIGHT, 16)
    assert torch.all(wide_image == 1)
    assert (wide_label, narrow_label) == ("wide", "narrow")


def test_apply_model_runs_ctc_training_and_saves_best_checkpoint(
    tmp_path,
    monkeypatch,
):
    images = [_rgba_image(16, 32), _rgba_image(32, 16)]
    dataset = build_dataset(images, ["ab", "ba"])
    train, val, _ = train_val_test_split(dataset, (0.5, 0.5, 0.0))
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        history = apply_model(
            build_CNN(),
            train,
            val,
            epochs=1,
            allow_early_stop=False,
            device="cpu",
            checkpoint_path=tmp_path / "best_model.pt",
        )
    finally:
        torch.set_num_threads(previous_threads)

    assert len(history["loss"]) == 1
    assert len(history["val_loss"]) == 1
    assert np.isfinite(history["loss"][0])
    checkpoint = torch.load(
        tmp_path / "best_model.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert checkpoint["character_vocabulary"]
