# Gender Classification with a Convolutional Neural Network

Binary classification of face images as **female** or **male** with a small
Keras **Sequential** convolutional neural network: two convolution +
max-pooling blocks (32 filters each), a 128-unit dense layer and a sigmoid
output, trained with Adam on binary cross-entropy for 10 epochs on 45,148
augmented images. On 11,649 held-out validation images it reaches **96.35%
accuracy** (F1 0.9631), against a majority-class baseline of 50.14%.

This is a dataset exercise in image classification, not a deployable system:
gender should not be inferred from a face in real-world use — see
[Limitations](#limitations). Fixes and adaptations relative to the original
notebook are documented in [`CHANGES.md`](CHANGES.md).

## Notebook

| Notebook | What it does |
|---|---|
| [`notebooks/gender_classification_cnn.ipynb`](notebooks/gender_classification_cnn.ipynb) | Image generators with augmentation, 2-block CNN (813,217 parameters), 10-epoch training with curves, single-image prediction, full validation evaluation with confusion matrix and majority baseline |

## Dataset

The images are **not included in this repository** (412 MB of face images;
`data/` is git-ignored). The notebook expects this folder layout, with one
folder per class:

```
data/
├── training_set/
│   ├── female/    22,686 images
│   └── male/      22,462 images
└── validation_set/
    ├── female/     5,841 images
    └── male/       5,808 images
```

| Split | Female | Male | Total |
|---|---:|---:|---:|
| Training | 22,686 | 22,462 | 45,148 |
| Validation | 5,841 | 5,808 | 11,649 |

Both splits are almost perfectly balanced. Folder names give
`class_indices = {'female': 0, 'male': 1}`, so the sigmoid output is the
probability that the face is male.

> **Dataset source/licence:** the source and licence of these face images
> are unconfirmed, and the demographics and labelling process are
> undocumented. The repository is therefore published **code-only**: to run
> the notebook, obtain a female/male face dataset you have the right to use
> and place it in the layout above. Do not redistribute the images without
> confirming their source and licence terms.

## Methods

- **Preprocessing:** images resized to 64×64 and rescaled to [0, 1]. The
  training set is augmented with random shear (0.2), zoom (0.2) and
  horizontal flips; the validation set is only rescaled, never augmented,
  and loaded with `shuffle=False` so predictions line up with true labels.
- **Model:** `Sequential` CNN — Conv2D(32, 3×3, ReLU) → MaxPool2D(2×2) →
  Conv2D(32, 3×3, ReLU) → MaxPool2D(2×2) → Flatten (6,272) → Dense(128,
  ReLU) → Dense(1, sigmoid); 813,217 trainable parameters. Adam optimizer,
  binary cross-entropy loss, batch size 32, 10 epochs.
  Python/NumPy/TensorFlow are seeded (42) for reproducibility.
- **Evaluation:** predictions on all 11,649 validation images at a 0.5
  threshold — accuracy/precision/recall/F1, classification report,
  confusion matrix, and a majority-class baseline.

## Results

Validation set (11,649 images: 5,841 female / 5,808 male), threshold 0.5,
precision/recall/F1 for the male class:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority baseline (always female) | 0.5014 | 0.0000 | 0.0000 | 0.0000 |
| CNN | **0.9635** | **0.9708** | **0.9556** | **0.9631** |

Confusion matrix: `[[5674, 167], [258, 5550]]` — 167 of 5,841 female images
(2.9%) are misclassified as male and 258 of 5,808 male images (4.4%) as
female, so errors are slightly more common on the male class.

Validation accuracy rose from 94.51% in epoch 1 to a peak of 96.57% in
epoch 8, then plateaued (96.38% and 96.35% in epochs 9–10), while training
accuracy reached 96.23%. Validation staying at or above training accuracy
is expected because the augmented training images are harder; there is no
sign of strong overfitting within 10 epochs, but the last epochs add
little. Training takes ~63 minutes on CPU (3,781.3 seconds, TensorFlow
2.22, 10 epochs).

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/gender_classification_cnn.ipynb
```

Place the images under `data/` in the layout above first, then run all
cells top to bottom; the notebook reads `../data/training_set` and
`../data/validation_set` relative to the `notebooks/` folder. Expect about
an hour of CPU training for the 10 epochs.

## Limitations

- **Binary labels:** the dataset only provides female/male labels; the
  model cannot represent anything outside that scheme, and gender is not
  something that should be inferred from a face in real-world use. This is
  a dataset exercise, not a deployable system.
- **Undocumented dataset bias:** the source, demographics and labelling
  process of the images are unknown, so performance may not transfer to
  other populations, ages, lighting or image quality. Possible
  near-duplicates between training and validation images would also
  inflate the score.
- **Small, untuned network:** 64×64 inputs, two convolutional blocks, no
  dropout or batch normalisation, and no hyperparameter search. Validation
  accuracy plateaued after epoch 8, so early stopping, regularisation or a
  larger input size would be the natural next steps.
- **Validation, not test:** the same held-out set is monitored during
  training and used for the final metrics, so the reported score is mildly
  optimistic compared with a never-seen test set.
