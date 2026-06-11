# AgriHealth New Dataset Classifier

This folder is a separate project for the newer multi-class leaf disease dataset. It is intentionally separate from the pushed corn baseline so the old four-class work stays clean.

The pipeline is dataset-agnostic. It reads one folder per class, builds stratified train/validation/test splits, applies train-only augmentation, extracts image features, trains a classifier, saves metrics, and supports single-image prediction.

## Dataset Layout

Place the new dataset here:

```text
new_dataset_project/
  dataset/
    Class_A/
      image_001.jpg
      image_002.jpg
    Class_B/
      image_001.jpg
    ...
```

The class names are inferred from the folder names. No disease class is hardcoded.

The dataset folder and zip files are ignored by Git so they are not pushed accidentally.

## Pipeline

The script is:

```text
train_new_dataset_model.py
```

It includes:

- stratified train/validation/test splitting
- RGB image loading with EXIF orientation correction
- optional leaf preprocessing with `none`, `crop`, or `mask`
- train-only augmentation levels: `none`, `light`, `strong`, and `field`
- synthetic field backgrounds using rough leaf masks and procedural soil/green textures
- HOG shape features, HSV color histograms, LBP texture features, and color/brightness statistics
- SVM, Random Forest, Extra Trees, and optional hybrid specialist modes
- robustness tests for rotation, brightness, zoom, and synthetic background shifts
- single-image prediction with orientation voting

## Recommended First Run

After placing the new dataset in `dataset/`, run:

```bash
python3 train_new_dataset_model.py \
  --data-dir dataset \
  --model extra_trees \
  --augmentation-level strong \
  --leaf-preprocess none
```

For a more field-oriented version:

```bash
python3 train_new_dataset_model.py \
  --data-dir dataset \
  --model extra_trees \
  --augmentation-level field \
  --leaf-preprocess none
```

If two classes are still too close after the first run, add a specialist classifier:

```bash
python3 train_new_dataset_model.py \
  --data-dir dataset \
  --model hybrid \
  --specialist-pair "Class_A" "Class_B" \
  --augmentation-level field
```

## Prediction

```bash
python3 train_new_dataset_model.py \
  --predict-image path/to/image.jpg \
  --model-file model_outputs/extra_trees_leaf_model.joblib \
  --prediction-orientations right_angles
```

The prediction command prints the per-orientation votes and the final prediction.

## Outputs

Training writes files to `model_outputs/`:

- saved model bundle
- validation and test metrics JSON
- classification report text files
- confusion matrix PNGs
- robustness results JSON

The `.joblib` model files are ignored by Git because they can become large. Metrics and figures can be committed separately if needed.

## Notes

This project should be trained and evaluated independently from the corn baseline. Once the new dataset is added, the first useful comparison will be:

- clean validation/test accuracy
- per-class recall and F1
- confusion pairs
- robustness under field background transforms
- prediction behavior under right-angle orientation voting
