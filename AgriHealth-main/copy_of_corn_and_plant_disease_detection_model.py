"""Corn and plant disease prediction model.

This script is meant to run locally from the AgriHealth project folder:

    python3 copy_of_corn_and_plant_disease_detection_model.py

The expected dataset layout is:

    data/
      Blight/
      Common_Rust/
      Gray_Leaf_Spot/
      Healthy/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image, ImageEnhance, ImageOps, UnidentifiedImageError
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from skimage.morphology import binary_closing, binary_opening, remove_small_holes, remove_small_objects
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "model_outputs"
CACHE_DIR = OUTPUT_DIR / "cache"
IMAGE_SIZE = (96, 96)
RANDOM_STATE = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ROBUSTNESS_TRANSFORMS = [
    "flip_lr",
    "rotate_90",
    "rotate_180",
    "rotate_270",
    "rotate_minus_15",
    "rotate_plus_15",
    "rotate_minus_30",
    "rotate_plus_30",
    "darker",
    "brighter",
    "very_dark",
    "very_bright",
    "contrast_plus",
    "contrast_minus",
    "zoom_in",
    "zoom_out",
    "field_soil",
    "field_green",
    "field_mixed",
]
LIGHT_AUGMENTATION_TRANSFORMS = [
    "flip_lr",
    "rotate_minus_15",
    "rotate_plus_15",
    "darker",
    "brighter",
    "contrast_plus",
]
STRONG_AUGMENTATION_TRANSFORMS = [
    "flip_lr",
    "rotate_minus_30",
    "rotate_minus_20",
    "rotate_minus_10",
    "rotate_plus_10",
    "rotate_plus_20",
    "rotate_plus_30",
    "very_dark",
    "darker",
    "brighter",
    "very_bright",
    "contrast_minus",
    "contrast_plus",
    "zoom_out",
    "zoom_in",
    "zoom_in_more",
]
FIELD_AUGMENTATION_TRANSFORMS = [
    *STRONG_AUGMENTATION_TRANSFORMS,
    "field_soil",
    "field_green",
    "field_mixed",
    "field_zoom_soil",
    "field_zoom_green",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a corn disease prediction model."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Folder containing one subfolder per class.",
    )
    parser.add_argument(
        "--model",
        choices=("svm", "forest", "extra_trees", "hybrid"),
        default="svm",
        help="Classifier to train. SVM is the default because it is strong and fast on these features.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.15,
        help="Fraction of images reserved for the final test set.",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.15,
        help="Fraction of images reserved for validation.",
    )
    parser.add_argument(
        "--augmentation-level",
        choices=("none", "light", "strong", "field"),
        default="light",
        help="Train-only image augmentation strength.",
    )
    parser.add_argument(
        "--leaf-preprocess",
        choices=("none", "crop", "mask"),
        default="none",
        help="Reduce background influence before feature extraction.",
    )
    parser.add_argument(
        "--predict-image",
        type=Path,
        help="Predict a single image instead of training.",
    )
    parser.add_argument(
        "--model-file",
        type=Path,
        default=OUTPUT_DIR / "hybrid_corn_disease_model.joblib",
        help="Saved model file to use with --predict-image.",
    )
    parser.add_argument(
        "--prediction-orientations",
        choices=("original", "right_angles", "right_angles_and_flip"),
        default="right_angles",
        help="Orientation voting strategy for --predict-image.",
    )
    parser.add_argument(
        "--no-augment-training",
        action="store_true",
        help="Deprecated alias for --augmentation-level none.",
    )
    args = parser.parse_args()
    if args.no_augment_training:
        args.augmentation_level = "none"
    return args


def find_image_paths(data_dir: Path) -> tuple[list[Path], list[str]]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")

    class_names = sorted(
        path.name for path in data_dir.iterdir() if path.is_dir() and not path.name.startswith(".")
    )
    if not class_names:
        raise ValueError(f"No class folders found in: {data_dir}")

    image_paths: list[Path] = []
    labels: list[str] = []
    for class_name in class_names:
        class_dir = data_dir / class_name
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append(image_path)
                labels.append(class_name)

    if not image_paths:
        raise ValueError(f"No supported image files found in: {data_dir}")

    return image_paths, labels


def load_rgb_image(image_path: Path) -> np.ndarray | None:
    try:
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.float32) / 255.0
    except (OSError, UnidentifiedImageError) as exc:
        print(f"Skipping unreadable image {image_path}: {exc}")
        return None


def make_leaf_mask(image: np.ndarray) -> np.ndarray:
    hsv = rgb2hsv(image)
    red = image[:, :, 0]
    green = image[:, :, 1]
    blue = image[:, :, 2]
    excess_green = 2 * green - red - blue

    vegetation_mask = (
        ((hsv[:, :, 0] > 0.10) & (hsv[:, :, 0] < 0.48) & (hsv[:, :, 1] > 0.18))
        | (excess_green > 0.05)
    )
    non_background_mask = hsv[:, :, 1] > 0.12
    mask = vegetation_mask | non_background_mask
    mask = binary_opening(mask)
    mask = binary_closing(mask)
    mask = remove_small_holes(mask, area_threshold=96)
    mask = remove_small_objects(mask, min_size=96)

    if np.mean(mask) < 0.05:
        return np.ones(image.shape[:2], dtype=bool)
    return mask


def preprocess_leaf(image: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return image

    mask = make_leaf_mask(image)
    rows, columns = np.where(mask)
    if len(rows) == 0 or len(columns) == 0:
        return image

    pad = 8
    row_min = max(0, rows.min() - pad)
    row_max = min(image.shape[0], rows.max() + pad + 1)
    col_min = max(0, columns.min() - pad)
    col_max = min(image.shape[1], columns.max() + pad + 1)

    cropped_image = image[row_min:row_max, col_min:col_max]
    cropped_mask = mask[row_min:row_max, col_min:col_max]

    if mode == "crop":
        return pil_to_image_array(
            image_array_to_pil(cropped_image).resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        )

    if mode == "mask":
        neutral_color = np.median(cropped_image[cropped_mask], axis=0)
        masked_image = np.zeros_like(cropped_image)
        masked_image[:] = neutral_color
        masked_image[cropped_mask] = cropped_image[cropped_mask]
        return pil_to_image_array(
            image_array_to_pil(masked_image).resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        )

    raise ValueError(f"Unknown leaf preprocessing mode: {mode}")


def image_array_to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(image, 0.0, 1.0) * 255).astype(np.uint8))


def pil_to_image_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def rotate_image(image: np.ndarray, degrees: float) -> np.ndarray:
    pil_image = image_array_to_pil(image)
    fill = tuple(np.mean(np.asarray(pil_image), axis=(0, 1)).astype(int).tolist())
    rotated = pil_image.rotate(
        degrees,
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=fill,
    )
    return pil_to_image_array(rotated)


def zoom_image(image: np.ndarray, scale: float) -> np.ndarray:
    pil_image = image_array_to_pil(image)
    width, height = pil_image.size
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = pil_image.resize((new_width, new_height), Image.Resampling.BILINEAR)

    if scale >= 1.0:
        left = (new_width - width) // 2
        top = (new_height - height) // 2
        return pil_to_image_array(resized.crop((left, top, left + width, top + height)))

    fill = tuple(np.mean(np.asarray(pil_image), axis=(0, 1)).astype(int).tolist())
    canvas = Image.new("RGB", (width, height), fill)
    left = (width - new_width) // 2
    top = (height - new_height) // 2
    canvas.paste(resized, (left, top))
    return pil_to_image_array(canvas)


def stable_seed_from_image(image: np.ndarray, salt: str) -> int:
    digest = hashlib.sha256()
    digest.update(np.asarray(image_array_to_pil(image)).tobytes())
    digest.update(salt.encode("utf-8"))
    return int.from_bytes(digest.digest()[:4], byteorder="big", signed=False)


def make_synthetic_background(kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    height, width = IMAGE_SIZE
    if kind == "soil":
        base_colors = np.array(
            [
                [0.30, 0.22, 0.14],
                [0.42, 0.33, 0.22],
                [0.22, 0.18, 0.12],
                [0.55, 0.48, 0.36],
            ],
            dtype=np.float32,
        )
    elif kind == "green":
        base_colors = np.array(
            [
                [0.12, 0.30, 0.10],
                [0.18, 0.42, 0.16],
                [0.28, 0.36, 0.18],
                [0.08, 0.22, 0.08],
            ],
            dtype=np.float32,
        )
    else:
        base_colors = np.array(
            [
                [0.30, 0.22, 0.14],
                [0.42, 0.33, 0.22],
                [0.13, 0.32, 0.12],
                [0.22, 0.40, 0.14],
            ],
            dtype=np.float32,
        )

    color_indices = rng.integers(0, len(base_colors), size=(height, width))
    background = base_colors[color_indices]
    noise = rng.normal(0.0, 0.045, size=(height, width, 3)).astype(np.float32)
    gradient = np.linspace(0.85, 1.15, width, dtype=np.float32)[None, :, None]
    return np.clip((background + noise) * gradient, 0.0, 1.0)


def composite_leaf_on_background(
    image: np.ndarray,
    background_kind: str,
    zoom_scale: float = 1.0,
) -> np.ndarray:
    working_image = zoom_image(image, zoom_scale) if zoom_scale != 1.0 else image
    mask = make_leaf_mask(working_image)
    if np.mean(mask) > 0.92:
        mask = rgb2hsv(working_image)[:, :, 1] > 0.12

    seed = stable_seed_from_image(working_image, f"{background_kind}:{zoom_scale}")
    background = make_synthetic_background(background_kind, seed)
    composite = background.copy()
    composite[mask] = working_image[mask]
    return composite


def transform_image(image: np.ndarray, transform_name: str) -> np.ndarray:
    pil_image = image_array_to_pil(image)
    if transform_name == "original":
        return image
    if transform_name == "flip_lr":
        return np.fliplr(image)
    if transform_name == "rotate_90":
        return np.rot90(image, k=1)
    if transform_name == "rotate_180":
        return np.rot90(image, k=2)
    if transform_name == "rotate_270":
        return np.rot90(image, k=3)
    if transform_name == "rotate_minus_30":
        return rotate_image(image, -30)
    if transform_name == "rotate_minus_20":
        return rotate_image(image, -20)
    if transform_name == "rotate_minus_15":
        return rotate_image(image, -15)
    if transform_name == "rotate_minus_10":
        return rotate_image(image, -10)
    if transform_name == "rotate_plus_10":
        return rotate_image(image, 10)
    if transform_name == "rotate_plus_15":
        return rotate_image(image, 15)
    if transform_name == "rotate_plus_20":
        return rotate_image(image, 20)
    if transform_name == "rotate_plus_30":
        return rotate_image(image, 30)
    if transform_name == "very_dark":
        return pil_to_image_array(ImageEnhance.Brightness(pil_image).enhance(0.70))
    if transform_name == "darker":
        return pil_to_image_array(ImageEnhance.Brightness(pil_image).enhance(0.85))
    if transform_name == "brighter":
        return pil_to_image_array(ImageEnhance.Brightness(pil_image).enhance(1.15))
    if transform_name == "very_bright":
        return pil_to_image_array(ImageEnhance.Brightness(pil_image).enhance(1.30))
    if transform_name == "contrast_minus":
        return pil_to_image_array(ImageEnhance.Contrast(pil_image).enhance(0.85))
    if transform_name == "contrast_plus":
        return pil_to_image_array(ImageEnhance.Contrast(pil_image).enhance(1.15))
    if transform_name == "zoom_out":
        return zoom_image(image, 0.85)
    if transform_name == "zoom_in":
        return zoom_image(image, 1.15)
    if transform_name == "zoom_in_more":
        return zoom_image(image, 1.30)
    if transform_name == "field_soil":
        return composite_leaf_on_background(image, "soil")
    if transform_name == "field_green":
        return composite_leaf_on_background(image, "green")
    if transform_name == "field_mixed":
        return composite_leaf_on_background(image, "mixed")
    if transform_name == "field_zoom_soil":
        return composite_leaf_on_background(image, "soil", zoom_scale=0.78)
    if transform_name == "field_zoom_green":
        return composite_leaf_on_background(image, "green", zoom_scale=0.78)

    raise ValueError(f"Unknown transform: {transform_name}")


def augmentation_transforms(augmentation_level: str) -> list[str]:
    if augmentation_level == "none":
        return []
    if augmentation_level == "light":
        return LIGHT_AUGMENTATION_TRANSFORMS
    if augmentation_level == "strong":
        return STRONG_AUGMENTATION_TRANSFORMS
    if augmentation_level == "field":
        return FIELD_AUGMENTATION_TRANSFORMS

    raise ValueError(f"Unknown augmentation level: {augmentation_level}")


def augment_images(image: np.ndarray, augmentation_level: str) -> list[np.ndarray]:
    return [
        transform_image(image, "original"),
        *[
            transform_image(image, transform_name)
            for transform_name in augmentation_transforms(augmentation_level)
        ],
    ]


def extract_features(image: np.ndarray) -> np.ndarray:
    """Combine shape, color, and texture features.

    The original notebook converted every image to grayscale, which throws away
    disease color cues. These features keep color and add leaf-spot texture.
    """
    gray = rgb2gray(image)
    hsv = rgb2hsv(image)

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(12, 12),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    color_features = []
    for channel in range(3):
        hist, _ = np.histogram(
            hsv[:, :, channel],
            bins=24,
            range=(0.0, 1.0),
            density=True,
        )
        color_features.append(hist)

    gray_u8 = (gray * 255).astype(np.uint8)
    lbp = local_binary_pattern(gray_u8, P=16, R=2, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=18, range=(0, 18), density=True)

    stats = np.array(
        [
            gray.mean(),
            gray.std(),
            hsv[:, :, 0].mean(),
            hsv[:, :, 1].mean(),
            hsv[:, :, 2].mean(),
            hsv[:, :, 1].std(),
            hsv[:, :, 2].std(),
        ],
        dtype=np.float32,
    )

    return np.concatenate([hog_features, *color_features, lbp_hist, stats]).astype(
        np.float32
    )


def build_feature_matrix(
    image_paths: list[Path],
    labels: list[str],
    augmentation_level: str = "none",
    leaf_preprocess: str = "none",
) -> tuple[np.ndarray, np.ndarray]:
    features = []
    clean_labels = []

    for index, (image_path, label) in enumerate(zip(image_paths, labels), start=1):
        image = load_rgb_image(image_path)
        if image is None:
            continue

        images_to_extract = augment_images(image, augmentation_level)
        for candidate_image in images_to_extract:
            features.append(extract_features(preprocess_leaf(candidate_image, leaf_preprocess)))
            clean_labels.append(label)

        if index % 500 == 0:
            print(f"Processed {index}/{len(image_paths)} images")

    return np.vstack(features), np.asarray(clean_labels)


def dataset_signature(image_paths: list[Path], labels: list[str], feature_mode: str) -> str:
    digest = hashlib.sha256()
    parts = [
        (
            f"{path.relative_to(PROJECT_DIR)}:{label}:"
            f"{path.stat().st_size}:{int(path.stat().st_mtime)}"
        )
        for path, label in zip(image_paths, labels)
    ]
    parts.insert(0, feature_mode)
    digest.update("|".join(parts).encode("utf-8"))
    return digest.hexdigest()[:16]


def load_or_build_feature_matrix(
    image_paths: list[Path],
    labels: list[str],
    augmentation_level: str = "none",
    leaf_preprocess: str = "none",
) -> tuple[np.ndarray, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feature_mode = f"augmentation_{augmentation_level}_leaf_{leaf_preprocess}_v3"
    cache_path = CACHE_DIR / f"features_{feature_mode}_{dataset_signature(image_paths, labels, feature_mode)}.joblib"

    if cache_path.exists():
        print(f"Loading cached features: {cache_path}")
        cached = joblib.load(cache_path)
        return cached["features"], cached["labels"]

    features, labels_array = build_feature_matrix(
        image_paths,
        labels,
        augmentation_level=augmentation_level,
        leaf_preprocess=leaf_preprocess,
    )
    joblib.dump({"features": features, "labels": labels_array}, cache_path)
    print(f"Saved feature cache: {cache_path}")
    return features, labels_array


def load_or_build_transformed_feature_matrix(
    image_paths: list[Path],
    labels: list[str],
    transform_name: str,
    leaf_preprocess: str = "none",
) -> tuple[np.ndarray, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feature_mode = f"transform_{transform_name}_leaf_{leaf_preprocess}_v2"
    cache_path = CACHE_DIR / f"features_{feature_mode}_{dataset_signature(image_paths, labels, feature_mode)}.joblib"

    if cache_path.exists():
        print(f"Loading cached {transform_name} features: {cache_path}")
        cached = joblib.load(cache_path)
        return cached["features"], cached["labels"]

    features = []
    clean_labels = []
    for index, (image_path, label) in enumerate(zip(image_paths, labels), start=1):
        image = load_rgb_image(image_path)
        if image is None:
            continue

        transformed_image = transform_image(image, transform_name)
        features.append(extract_features(preprocess_leaf(transformed_image, leaf_preprocess)))
        clean_labels.append(label)

        if index % 500 == 0:
            print(f"Processed {index}/{len(image_paths)} {transform_name} images")

    features_array = np.vstack(features)
    labels_array = np.asarray(clean_labels)
    joblib.dump({"features": features_array, "labels": labels_array}, cache_path)
    print(f"Saved {transform_name} feature cache: {cache_path}")
    return features_array, labels_array


def make_classifier(model_name: str):
    if model_name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=700,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    if model_name == "forest":
        return RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    return Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LinearSVC(
                    C=1.0,
                    class_weight="balanced",
                    dual="auto",
                    max_iter=8000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def apply_hybrid_classifier(hybrid_model: dict, features: np.ndarray) -> np.ndarray:
    base_model = hybrid_model["base_model"]
    specialist_model = hybrid_model["specialist_model"]
    specialist_classes = hybrid_model["specialist_classes"]
    threshold = hybrid_model["threshold"]
    margin = hybrid_model["margin"]

    predictions = base_model.predict(features)
    candidate_mask = np.isin(predictions, specialist_classes)
    if not np.any(candidate_mask):
        return predictions

    specialist_probabilities = specialist_model.predict_proba(features[candidate_mask])
    specialist_predictions = specialist_model.classes_[
        np.argmax(specialist_probabilities, axis=1)
    ]
    sorted_probabilities = np.sort(specialist_probabilities, axis=1)
    confidence = sorted_probabilities[:, -1]
    confidence_margin = sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
    override_mask = (confidence >= threshold) & (confidence_margin >= margin)

    candidate_indices = np.where(candidate_mask)[0]
    predictions[candidate_indices[override_mask]] = specialist_predictions[override_mask]
    return predictions


def train_hybrid_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    class_names: list[str],
) -> dict:
    specialist_classes = ["Blight", "Gray_Leaf_Spot"]
    base_model = make_classifier("forest")
    base_model.fit(x_train, y_train)

    specialist_mask = np.isin(y_train, specialist_classes)
    specialist_model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=0.1,
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    specialist_model.fit(x_train[specialist_mask], y_train[specialist_mask])

    best_config = None
    for threshold in np.linspace(0.5, 0.95, 10):
        for margin in np.linspace(0.0, 0.5, 6):
            candidate_model = {
                "kind": "hybrid",
                "base_model": base_model,
                "specialist_model": specialist_model,
                "specialist_classes": specialist_classes,
                "threshold": float(threshold),
                "margin": float(margin),
            }
            val_predictions = apply_hybrid_classifier(candidate_model, x_val)
            val_accuracy = accuracy_score(y_val, val_predictions)
            val_macro_f1 = f1_score(
                y_val,
                val_predictions,
                labels=class_names,
                average="macro",
            )
            score = val_macro_f1 + 0.25 * val_accuracy
            if best_config is None or score > best_config["score"]:
                best_config = {
                    "score": float(score),
                    "threshold": float(threshold),
                    "margin": float(margin),
                    "validation_accuracy": float(val_accuracy),
                    "validation_macro_f1": float(val_macro_f1),
                }

    print(
        "Hybrid tuning selected "
        f"threshold={best_config['threshold']:.2f}, "
        f"margin={best_config['margin']:.2f}, "
        f"validation_macro_f1={best_config['validation_macro_f1']:.4f}"
    )
    return {
        "kind": "hybrid",
        "base_model": base_model,
        "specialist_model": specialist_model,
        "specialist_classes": specialist_classes,
        "threshold": best_config["threshold"],
        "margin": best_config["margin"],
        "validation_tuning": best_config,
    }


def train_classifier(
    model_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    class_names: list[str],
):
    if model_name == "hybrid":
        return train_hybrid_classifier(x_train, y_train, x_val, y_val, class_names)

    classifier = make_classifier(model_name)
    classifier.fit(x_train, y_train)
    return classifier


def predict_classifier(classifier, features: np.ndarray) -> np.ndarray:
    if isinstance(classifier, dict) and classifier.get("kind") == "hybrid":
        return apply_hybrid_classifier(classifier, features)

    return classifier.predict(features)


def prediction_transforms(strategy: str) -> list[str]:
    if strategy == "original":
        return ["original"]
    if strategy == "right_angles":
        return ["original", "rotate_90", "rotate_180", "rotate_270"]
    if strategy == "right_angles_and_flip":
        return [
            "original",
            "rotate_90",
            "rotate_180",
            "rotate_270",
            "flip_lr",
        ]

    raise ValueError(f"Unknown prediction orientation strategy: {strategy}")


def predict_single_image(
    image_path: Path,
    model_file: Path,
    orientation_strategy: str,
    leaf_preprocess: str,
) -> dict:
    if not model_file.exists():
        raise FileNotFoundError(f"Saved model not found: {model_file}")

    model_bundle = joblib.load(model_file)
    classifier = model_bundle["model"]
    class_names = model_bundle["class_names"]
    saved_leaf_preprocess = model_bundle.get("leaf_preprocess")
    if saved_leaf_preprocess and leaf_preprocess == "none":
        leaf_preprocess = saved_leaf_preprocess

    image = load_rgb_image(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    votes = []
    per_transform = []
    for transform_name in prediction_transforms(orientation_strategy):
        transformed_image = transform_image(image, transform_name)
        prepared_image = preprocess_leaf(transformed_image, leaf_preprocess)
        features = extract_features(prepared_image).reshape(1, -1)
        prediction = predict_classifier(classifier, features)[0]
        votes.append(prediction)
        per_transform.append(
            {
                "transform": transform_name,
                "prediction": str(prediction),
            }
        )

    labels, counts = np.unique(np.asarray(votes), return_counts=True)
    max_count = int(np.max(counts))
    winners = {str(label) for label, count in zip(labels, counts) if count == max_count}
    original_prediction = str(per_transform[0]["prediction"])
    predicted_label = original_prediction if original_prediction in winners else sorted(winners)[0]
    vote_count = max_count

    return {
        "image": str(image_path),
        "model_file": str(model_file),
        "prediction": predicted_label,
        "vote_confidence": float(vote_count / len(votes)),
        "votes": {
            str(label): int(count)
            for label, count in zip(labels, counts)
        },
        "per_transform": per_transform,
        "class_names": class_names,
        "orientation_strategy": orientation_strategy,
        "leaf_preprocess": leaf_preprocess,
    }


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=class_names)

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def make_confusion_matrix_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, dict[str, int]]:
    matrix = confusion_matrix(y_true, y_pred, labels=class_names)
    return {
        actual: {
            predicted: int(matrix[row_index, column_index])
            for column_index, predicted in enumerate(class_names)
        }
        for row_index, actual in enumerate(class_names)
    }


def class_recall_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, float]:
    recalls = {}
    for class_name in class_names:
        class_mask = y_true == class_name
        recalls[class_name] = float(np.mean(y_pred[class_mask] == class_name))
    return recalls


def evaluate_robustness(
    classifier,
    test_paths: list[Path],
    test_labels: list[str],
    class_names: list[str],
    leaf_preprocess: str,
) -> dict[str, dict]:
    results = {}
    print("\nRobustness checks:")
    for transform_name in ROBUSTNESS_TRANSFORMS:
        transformed_features, transformed_labels = load_or_build_transformed_feature_matrix(
            test_paths,
            test_labels,
            transform_name,
            leaf_preprocess=leaf_preprocess,
        )
        transformed_predictions = predict_classifier(classifier, transformed_features)
        transformed_accuracy = accuracy_score(
            transformed_labels,
            transformed_predictions,
        )
        recalls = class_recall_dict(
            transformed_labels,
            transformed_predictions,
            class_names,
        )
        print(
            f"  {transform_name}: accuracy={transformed_accuracy:.4f}, "
            f"Gray_Leaf_Spot recall={recalls['Gray_Leaf_Spot']:.4f}"
        )
        results[transform_name] = {
            "accuracy": float(transformed_accuracy),
            "class_recall": recalls,
        }
    return results


def print_class_counts(name: str, labels: np.ndarray) -> None:
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\n{name} class counts:")
    for class_name, count in zip(unique, counts):
        print(f"  {class_name}: {count}")


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    OUTPUT_DIR.mkdir(exist_ok=True)

    if args.predict_image:
        result = predict_single_image(
            image_path=args.predict_image.resolve(),
            model_file=args.model_file.resolve(),
            orientation_strategy=args.prediction_orientations,
            leaf_preprocess=args.leaf_preprocess,
        )
        print(json.dumps(result, indent=2))
        return

    image_paths, labels = find_image_paths(data_dir)
    labels_array = np.asarray(labels)
    class_names = sorted(np.unique(labels_array).tolist())

    print(f"Dataset: {data_dir}")
    print(f"Images found: {len(image_paths)}")
    print_class_counts("Full dataset", labels_array)

    temp_size = args.test_size + args.val_size
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths,
        labels_array,
        test_size=temp_size,
        stratify=labels_array,
        random_state=RANDOM_STATE,
    )
    relative_test_size = args.test_size / temp_size
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=relative_test_size,
        stratify=temp_labels,
        random_state=RANDOM_STATE,
    )

    print(f"\nTraining augmentation level: {args.augmentation_level}")
    x_train, y_train = load_or_build_feature_matrix(
        list(train_paths),
        list(train_labels),
        augmentation_level=args.augmentation_level,
        leaf_preprocess=args.leaf_preprocess,
    )
    x_val, y_val = load_or_build_feature_matrix(
        list(val_paths),
        list(val_labels),
        augmentation_level="none",
        leaf_preprocess=args.leaf_preprocess,
    )
    x_test, y_test = load_or_build_feature_matrix(
        list(test_paths),
        list(test_labels),
        augmentation_level="none",
        leaf_preprocess=args.leaf_preprocess,
    )

    print(f"\nTrain feature matrix shape: {x_train.shape}")
    print(f"Validation feature matrix shape: {x_val.shape}")
    print(f"Test feature matrix shape: {x_test.shape}")

    print_class_counts("Train", y_train)
    print_class_counts("Validation", y_val)
    print_class_counts("Test", y_test)

    print(f"\nTraining {args.model} classifier...")
    classifier = train_classifier(args.model, x_train, y_train, x_val, y_val, class_names)

    val_pred = predict_classifier(classifier, x_val)
    test_pred = predict_classifier(classifier, x_test)
    val_accuracy = accuracy_score(y_val, val_pred)
    test_accuracy = accuracy_score(y_test, test_pred)

    report = classification_report(
        y_test,
        test_pred,
        labels=class_names,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print(f"\nValidation accuracy: {val_accuracy:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print("\nTest classification report:")
    print(report)

    robustness_results = evaluate_robustness(
        classifier,
        list(test_paths),
        list(test_labels),
        class_names,
        args.leaf_preprocess,
    )

    model_path = OUTPUT_DIR / f"{args.model}_corn_disease_model.joblib"
    matrix_path = OUTPUT_DIR / f"{args.model}_confusion_matrix.png"
    metrics_path = OUTPUT_DIR / f"{args.model}_metrics.json"
    report_path = OUTPUT_DIR / f"{args.model}_classification_report.txt"

    joblib.dump(
        {
            "model": classifier,
            "class_names": class_names,
            "image_size": IMAGE_SIZE,
            "feature_version": "hog_hsv_lbp_leaf_v2",
            "leaf_preprocess": args.leaf_preprocess,
            "augmentation_level": args.augmentation_level,
        },
        model_path,
    )
    save_confusion_matrix(y_test, test_pred, class_names, matrix_path)

    metrics = {
        "dataset": str(data_dir),
        "model": args.model,
        "image_count": int(len(labels_array)),
        "training_augmentation_level": args.augmentation_level,
        "leaf_preprocess": args.leaf_preprocess,
        "class_counts": {
            class_name: int(count)
            for class_name, count in zip(*np.unique(labels_array, return_counts=True))
        },
        "validation_accuracy": float(val_accuracy),
        "test_accuracy": float(test_accuracy),
        "class_names": class_names,
        "confusion_matrix": make_confusion_matrix_dict(y_test, test_pred, class_names),
        "robustness": robustness_results,
    }
    if isinstance(classifier, dict) and classifier.get("kind") == "hybrid":
        metrics["hybrid"] = {
            "specialist_classes": classifier["specialist_classes"],
            "threshold": classifier["threshold"],
            "margin": classifier["margin"],
            "validation_tuning": classifier["validation_tuning"],
        }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report_path.write_text(report, encoding="utf-8")

    print("\nSaved outputs:")
    print(f"  Model: {model_path}")
    print(f"  Metrics: {metrics_path}")
    print(f"  Classification report: {report_path}")
    print(f"  Confusion matrix: {matrix_path}")


if __name__ == "__main__":
    main()
