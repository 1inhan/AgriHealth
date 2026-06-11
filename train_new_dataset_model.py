"""Train and evaluate a dataset-agnostic leaf disease classifier.

Expected dataset layout:

    dataset/
      Class_A/
      Class_B/
      ...

The code keeps the useful robustness pieces from the corn baseline while avoiding
hardcoded class names. It can be used for a new 23-class dataset or any other
folder-per-class leaf image dataset.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass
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
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR / "dataset"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "model_outputs"
RANDOM_STATE = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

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


@dataclass
class ModelBundle:
    model: object
    class_names: list[str]
    image_size: tuple[int, int]
    leaf_preprocess: str
    model_name: str
    specialist_pair: tuple[str, str] | None


class SpecialistHybridClassifier:
    """Broad classifier with a second pass for one known close class pair."""

    def __init__(self, broad_model: object, specialist_model: object, specialist_pair: tuple[str, str]):
        self.broad_model = broad_model
        self.specialist_model = specialist_model
        self.specialist_pair = specialist_pair

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "SpecialistHybridClassifier":
        self.broad_model.fit(features, labels)
        pair_mask = np.isin(labels, self.specialist_pair)
        if pair_mask.sum() < 2:
            raise ValueError(
                "Specialist pair does not have enough training examples: "
                f"{self.specialist_pair}"
            )
        self.specialist_model.fit(features[pair_mask], labels[pair_mask])
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        broad_predictions = np.asarray(self.broad_model.predict(features), dtype=object)
        pair_mask = np.isin(broad_predictions, self.specialist_pair)
        if pair_mask.any():
            broad_predictions[pair_mask] = self.specialist_model.predict(features[pair_mask])
        return broad_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or run a leaf disease classifier.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--image-size", type=int, default=96, help="Square image size for feature extraction.")
    parser.add_argument(
        "--model",
        choices=("svm", "forest", "extra_trees", "hybrid"),
        default="extra_trees",
    )
    parser.add_argument(
        "--specialist-pair",
        nargs=2,
        metavar=("CLASS_A", "CLASS_B"),
        help="Required for --model hybrid. Re-checks predictions for this close class pair.",
    )
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument(
        "--augmentation-level",
        choices=("none", "light", "strong", "field"),
        default="strong",
    )
    parser.add_argument(
        "--leaf-preprocess",
        choices=("none", "crop", "mask"),
        default="none",
        help="Optional rough background reduction before feature extraction.",
    )
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--predict-image", type=Path)
    parser.add_argument(
        "--model-file",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "extra_trees_leaf_model.joblib",
    )
    parser.add_argument(
        "--prediction-orientations",
        choices=("original", "right_angles", "right_angles_and_flip"),
        default="right_angles",
    )
    return parser.parse_args()


def find_image_paths(data_dir: Path) -> tuple[list[Path], list[str], list[str]]:
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {data_dir}\n"
            "Create it with one subfolder per class before training."
        )

    class_names = sorted(
        path.name for path in data_dir.iterdir() if path.is_dir() and not path.name.startswith(".")
    )
    if not class_names:
        raise ValueError(f"No class folders found in: {data_dir}")

    image_paths: list[Path] = []
    labels: list[str] = []
    for class_name in class_names:
        for image_path in sorted((data_dir / class_name).rglob("*")):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append(image_path)
                labels.append(class_name)

    if not image_paths:
        raise ValueError(f"No supported images found in: {data_dir}")

    return image_paths, labels, class_names


def load_rgb_image(image_path: Path, image_size: tuple[int, int]) -> np.ndarray | None:
    try:
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = image.resize(image_size, Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.float32) / 255.0
    except (OSError, UnidentifiedImageError) as exc:
        print(f"Skipping unreadable image {image_path}: {exc}")
        return None


def pil_from_array(image: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(image * 255.0, 0, 255).astype(np.uint8))


def array_from_pil(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def make_leaf_mask(image: np.ndarray) -> np.ndarray:
    hsv = rgb2hsv(image)
    hue = hsv[..., 0]
    saturation = hsv[..., 1]
    value = hsv[..., 2]

    green_mask = (hue > 0.12) & (hue < 0.48) & (saturation > 0.12) & (value > 0.12)
    yellow_brown_mask = (hue > 0.04) & (hue < 0.18) & (saturation > 0.10) & (value > 0.10)
    dark_lesion_mask = (saturation > 0.08) & (value > 0.05) & (value < 0.65)
    mask = green_mask | yellow_brown_mask | dark_lesion_mask

    mask = binary_opening(mask)
    mask = binary_closing(mask)
    mask = remove_small_objects(mask, min_size=64)
    mask = remove_small_holes(mask, area_threshold=64)
    return np.asarray(mask, dtype=bool)


def preprocess_leaf(image: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return image

    mask = make_leaf_mask(image)
    if not mask.any():
        return image

    if mode == "mask":
        masked = np.ones_like(image)
        masked[mask] = image[mask]
        return masked

    rows, cols = np.where(mask)
    y0, y1 = rows.min(), rows.max() + 1
    x0, x1 = cols.min(), cols.max() + 1
    crop = image[y0:y1, x0:x1]
    resized = pil_from_array(crop).resize((image.shape[1], image.shape[0]), Image.Resampling.BILINEAR)
    return array_from_pil(resized)


def zoom_image(image: np.ndarray, factor: float) -> np.ndarray:
    pil_image = pil_from_array(image)
    width, height = pil_image.size
    if factor > 1.0:
        new_w = max(1, int(width / factor))
        new_h = max(1, int(height / factor))
        left = (width - new_w) // 2
        top = (height - new_h) // 2
        cropped = pil_image.crop((left, top, left + new_w, top + new_h))
        return array_from_pil(cropped.resize((width, height), Image.Resampling.BILINEAR))

    new_w = max(1, int(width * factor))
    new_h = max(1, int(height * factor))
    resized = pil_image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), (245, 245, 245))
    canvas.paste(resized, ((width - new_w) // 2, (height - new_h) // 2))
    return array_from_pil(canvas)


def make_field_background(shape: tuple[int, int, int], style: str) -> np.ndarray:
    height, width, _ = shape
    rng = np.random.default_rng(RANDOM_STATE + abs(hash(style)) % 1000)
    if style == "soil":
        base_colors = np.array([[0.27, 0.19, 0.11], [0.39, 0.29, 0.18], [0.50, 0.40, 0.27]])
    elif style == "green":
        base_colors = np.array([[0.16, 0.32, 0.12], [0.25, 0.45, 0.18], [0.36, 0.55, 0.23]])
    else:
        base_colors = np.array([[0.30, 0.22, 0.13], [0.21, 0.38, 0.16], [0.48, 0.42, 0.29]])

    choices = rng.integers(0, len(base_colors), size=(height, width))
    background = base_colors[choices]
    noise = rng.normal(0.0, 0.045, size=(height, width, 3))
    gradient = np.linspace(0.88, 1.12, width, dtype=np.float32)[None, :, None]
    return np.clip((background + noise) * gradient, 0.0, 1.0)


def composite_on_field(image: np.ndarray, style: str, zoom_factor: float | None = None) -> np.ndarray:
    working = zoom_image(image, zoom_factor) if zoom_factor else image
    mask = make_leaf_mask(working)
    if not mask.any():
        return working
    background = make_field_background(working.shape, style)
    composite = background.copy()
    composite[mask] = working[mask]
    return composite


def apply_transform(image: np.ndarray, transform_name: str) -> np.ndarray:
    pil_image = pil_from_array(image)

    if transform_name == "original":
        return image
    if transform_name == "flip_lr":
        return array_from_pil(ImageOps.mirror(pil_image))
    if transform_name == "rotate_90":
        return array_from_pil(pil_image.rotate(90, expand=False, fillcolor=(245, 245, 245)))
    if transform_name == "rotate_180":
        return array_from_pil(pil_image.rotate(180, expand=False, fillcolor=(245, 245, 245)))
    if transform_name == "rotate_270":
        return array_from_pil(pil_image.rotate(270, expand=False, fillcolor=(245, 245, 245)))
    if transform_name.startswith("rotate_minus_"):
        degrees = -int(transform_name.replace("rotate_minus_", ""))
        return array_from_pil(pil_image.rotate(degrees, expand=False, fillcolor=(245, 245, 245)))
    if transform_name.startswith("rotate_plus_"):
        degrees = int(transform_name.replace("rotate_plus_", ""))
        return array_from_pil(pil_image.rotate(degrees, expand=False, fillcolor=(245, 245, 245)))
    if transform_name == "darker":
        return array_from_pil(ImageEnhance.Brightness(pil_image).enhance(0.75))
    if transform_name == "brighter":
        return array_from_pil(ImageEnhance.Brightness(pil_image).enhance(1.25))
    if transform_name == "very_dark":
        return array_from_pil(ImageEnhance.Brightness(pil_image).enhance(0.55))
    if transform_name == "very_bright":
        return array_from_pil(ImageEnhance.Brightness(pil_image).enhance(1.45))
    if transform_name == "contrast_minus":
        return array_from_pil(ImageEnhance.Contrast(pil_image).enhance(0.75))
    if transform_name == "contrast_plus":
        return array_from_pil(ImageEnhance.Contrast(pil_image).enhance(1.35))
    if transform_name == "zoom_in":
        return zoom_image(image, 1.18)
    if transform_name == "zoom_in_more":
        return zoom_image(image, 1.35)
    if transform_name == "zoom_out":
        return zoom_image(image, 0.78)
    if transform_name == "field_soil":
        return composite_on_field(image, "soil")
    if transform_name == "field_green":
        return composite_on_field(image, "green")
    if transform_name == "field_mixed":
        return composite_on_field(image, "mixed")
    if transform_name == "field_zoom_soil":
        return composite_on_field(image, "soil", zoom_factor=0.72)
    if transform_name == "field_zoom_green":
        return composite_on_field(image, "green", zoom_factor=0.72)

    raise ValueError(f"Unknown transform: {transform_name}")


def augmentation_transforms(level: str) -> list[str]:
    if level == "none":
        return []
    if level == "light":
        return LIGHT_AUGMENTATION_TRANSFORMS
    if level == "strong":
        return STRONG_AUGMENTATION_TRANSFORMS
    if level == "field":
        return FIELD_AUGMENTATION_TRANSFORMS
    raise ValueError(f"Unknown augmentation level: {level}")


def extract_features(image: np.ndarray) -> np.ndarray:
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

    hsv_histograms = []
    for channel in range(3):
        hist, _ = np.histogram(hsv[..., channel], bins=24, range=(0, 1), density=True)
        hsv_histograms.append(hist.astype(np.float32))

    lbp = local_binary_pattern(gray, P=16, R=2, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=18, range=(0, 18), density=True)

    rgb_means = image.reshape(-1, 3).mean(axis=0)
    rgb_stds = image.reshape(-1, 3).std(axis=0)
    hsv_means = hsv.reshape(-1, 3).mean(axis=0)
    hsv_stds = hsv.reshape(-1, 3).std(axis=0)
    gray_stats = np.array([gray.mean(), gray.std(), np.percentile(gray, 10), np.percentile(gray, 90)])

    return np.concatenate(
        [
            hog_features,
            *hsv_histograms,
            lbp_hist.astype(np.float32),
            rgb_means,
            rgb_stds,
            hsv_means,
            hsv_stds,
            gray_stats,
        ]
    ).astype(np.float32)


def build_feature_matrix(
    image_paths: list[Path],
    labels: list[str],
    image_size: tuple[int, int],
    leaf_preprocess: str,
    transforms: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    transforms = transforms or []
    features: list[np.ndarray] = []
    expanded_labels: list[str] = []

    for image_path, label in zip(image_paths, labels):
        image = load_rgb_image(image_path, image_size)
        if image is None:
            continue

        variants = [image]
        variants.extend(apply_transform(image, name) for name in transforms)

        for variant in variants:
            processed = preprocess_leaf(variant, leaf_preprocess)
            features.append(extract_features(processed))
            expanded_labels.append(label)

    if not features:
        raise ValueError("No features were extracted. Check the dataset images.")

    return np.vstack(features), np.asarray(expanded_labels)


def build_model(model_name: str, specialist_pair: tuple[str, str] | None = None) -> object:
    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LinearSVC(C=1.0, class_weight="balanced", max_iter=10000, dual=False)),
        ]
    )
    forest = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    extra_trees = ExtraTreesClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    if model_name == "svm":
        return svm
    if model_name == "forest":
        return forest
    if model_name == "extra_trees":
        return extra_trees
    if model_name == "hybrid":
        if specialist_pair is None:
            raise ValueError("--model hybrid requires --specialist-pair CLASS_A CLASS_B")
        return SpecialistHybridClassifier(
            broad_model=clone(extra_trees),
            specialist_model=clone(svm),
            specialist_pair=specialist_pair,
        )
    raise ValueError(f"Unknown model: {model_name}")


def make_splits(
    image_paths: list[Path],
    labels: list[str],
    test_size: float,
    val_size: float,
) -> tuple[list[Path], list[Path], list[Path], list[str], list[str], list[str]]:
    counts = Counter(labels)
    too_small = [label for label, count in counts.items() if count < 3]
    if too_small:
        raise ValueError(
            "Each class needs at least 3 images for train/validation/test splitting. "
            f"Too small: {too_small}"
        )

    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        image_paths,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=RANDOM_STATE,
    )

    adjusted_val_size = val_size / (1.0 - test_size)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths,
        train_val_labels,
        test_size=adjusted_val_size,
        stratify=train_val_labels,
        random_state=RANDOM_STATE,
    )

    return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels


def save_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str,
) -> None:
    matrix = confusion_matrix(labels, predictions, labels=class_names)
    size = max(8, min(18, len(class_names) * 0.55))
    plt.figure(figsize=(size, size))
    sns.heatmap(matrix, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def evaluate_split(
    model: object,
    features: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    output_dir: Path,
    split_name: str,
) -> dict:
    predictions = model.predict(features)
    report_dict = classification_report(
        labels,
        predictions,
        labels=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        labels,
        predictions,
        labels=class_names,
        zero_division=0,
    )
    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, labels=class_names, average="macro", zero_division=0)
    weighted_f1 = f1_score(labels, predictions, labels=class_names, average="weighted", zero_division=0)

    (output_dir / f"{split_name}_classification_report.txt").write_text(report_text)
    save_confusion_matrix(
        labels,
        predictions,
        class_names,
        output_dir / f"{split_name}_confusion_matrix.png",
        f"{split_name.title()} Confusion Matrix",
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "classification_report": report_dict,
    }


def evaluate_robustness(
    model: object,
    test_paths: list[Path],
    test_labels: list[str],
    class_names: list[str],
    image_size: tuple[int, int],
    leaf_preprocess: str,
) -> dict:
    results = {}
    for transform_name in ROBUSTNESS_TRANSFORMS:
        features: list[np.ndarray] = []
        labels: list[str] = []
        for image_path, label in zip(test_paths, test_labels):
            image = load_rgb_image(image_path, image_size)
            if image is None:
                continue
            transformed = apply_transform(image, transform_name)
            processed = preprocess_leaf(transformed, leaf_preprocess)
            features.append(extract_features(processed))
            labels.append(label)

        if not features:
            continue

        y_true = np.asarray(labels)
        y_pred = model.predict(np.vstack(features))
        report = classification_report(
            y_true,
            y_pred,
            labels=class_names,
            output_dict=True,
            zero_division=0,
        )
        results[transform_name] = {
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, labels=class_names, average="macro", zero_division=0),
            "per_class_recall": {
                class_name: report[class_name]["recall"] for class_name in class_names
            },
        }

    return results


def train(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    image_size = (args.image_size, args.image_size)
    specialist_pair = tuple(args.specialist_pair) if args.specialist_pair else None

    image_paths, labels, class_names = find_image_paths(args.data_dir)
    counts = Counter(labels)
    print("Class counts:")
    for class_name in class_names:
        print(f"  {class_name}: {counts[class_name]}")

    train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = make_splits(
        image_paths,
        labels,
        test_size=args.test_size,
        val_size=args.val_size,
    )

    transforms = augmentation_transforms(args.augmentation_level)
    print(f"Building training features with {args.augmentation_level} augmentation...")
    x_train, y_train = build_feature_matrix(
        train_paths,
        train_labels,
        image_size=image_size,
        leaf_preprocess=args.leaf_preprocess,
        transforms=transforms,
    )
    print("Building validation features...")
    x_val, y_val = build_feature_matrix(
        val_paths,
        val_labels,
        image_size=image_size,
        leaf_preprocess=args.leaf_preprocess,
    )
    print("Building test features...")
    x_test, y_test = build_feature_matrix(
        test_paths,
        test_labels,
        image_size=image_size,
        leaf_preprocess=args.leaf_preprocess,
    )

    model = build_model(args.model, specialist_pair=specialist_pair)
    print(f"Training {args.model} model on {len(y_train)} feature rows...")
    model.fit(x_train, y_train)

    print("Evaluating validation and test splits...")
    validation_metrics = evaluate_split(model, x_val, y_val, class_names, output_dir, "validation")
    test_metrics = evaluate_split(model, x_test, y_test, class_names, output_dir, "test")

    metrics = {
        "data_dir": str(args.data_dir.resolve()),
        "image_count": len(image_paths),
        "class_counts": dict(counts),
        "class_names": class_names,
        "model": args.model,
        "specialist_pair": list(specialist_pair) if specialist_pair else None,
        "augmentation_level": args.augmentation_level,
        "leaf_preprocess": args.leaf_preprocess,
        "image_size": image_size,
        "validation": validation_metrics,
        "test": test_metrics,
    }

    if not args.skip_robustness:
        print("Running robustness tests...")
        metrics["robustness"] = evaluate_robustness(
            model,
            test_paths,
            test_labels,
            class_names,
            image_size=image_size,
            leaf_preprocess=args.leaf_preprocess,
        )

    metrics_path = output_dir / f"{args.model}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    model_file = output_dir / f"{args.model}_leaf_model.joblib"
    bundle = ModelBundle(
        model=model,
        class_names=class_names,
        image_size=image_size,
        leaf_preprocess=args.leaf_preprocess,
        model_name=args.model,
        specialist_pair=specialist_pair,
    )
    joblib.dump(bundle, model_file)

    print(f"Saved metrics: {metrics_path}")
    print(f"Saved model: {model_file}")
    print(f"Validation accuracy: {validation_metrics['accuracy']:.4f}")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")


def prediction_transforms(mode: str) -> list[str]:
    if mode == "original":
        return ["original"]
    if mode == "right_angles":
        return ["original", "rotate_90", "rotate_180", "rotate_270"]
    if mode == "right_angles_and_flip":
        return ["original", "rotate_90", "rotate_180", "rotate_270", "flip_lr"]
    raise ValueError(f"Unknown prediction orientation mode: {mode}")


def predict(args: argparse.Namespace) -> None:
    if not args.predict_image:
        raise ValueError("--predict-image is required for prediction")
    if not args.model_file.exists():
        raise FileNotFoundError(f"Model file not found: {args.model_file}")

    bundle: ModelBundle = joblib.load(args.model_file)
    image = load_rgb_image(args.predict_image, bundle.image_size)
    if image is None:
        raise ValueError(f"Could not read prediction image: {args.predict_image}")

    votes = []
    for transform_name in prediction_transforms(args.prediction_orientations):
        transformed = apply_transform(image, transform_name)
        processed = preprocess_leaf(transformed, bundle.leaf_preprocess)
        features = extract_features(processed).reshape(1, -1)
        prediction = str(bundle.model.predict(features)[0])
        votes.append(prediction)
        print(f"{transform_name}: {prediction}")

    vote_counts = Counter(votes)
    top_count = max(vote_counts.values())
    tied = {label for label, count in vote_counts.items() if count == top_count}
    final_prediction = votes[0] if votes[0] in tied else vote_counts.most_common(1)[0][0]
    print(f"Final prediction: {final_prediction}")


def main() -> None:
    args = parse_args()
    if args.predict_image:
        predict(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
