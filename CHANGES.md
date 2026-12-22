# Changes from the original notebook

Original: `convolutional_neural_network.ipynb` — a cats-vs-dogs CNN template
(ImageDataGenerator with rescale/shear/zoom/flip, 64×64 inputs,
Conv32–MaxPool–Conv32–MaxPool–Flatten–Dense128–Dense1 sigmoid, Adam, binary
cross-entropy, 10 epochs, single-image prediction).

The author's actual dataset is female/male face images, so the notebook was
adapted to that task. Architecture, augmentation, epochs, batch size and
overall Part 1–4 structure are unchanged.

## Adaptations

- **Task and labels:** cats/dogs → female/male. Folder names give
  `class_indices = {'female': 0, 'male': 1}`, so the sigmoid output is
  P(male).
- **Data paths:** `training_set` / `test_set` → `../data/training_set` and
  `../data/validation_set` (the provided held-out set is named Validation).
  The six training parts (female1–3, male1–3) are merged into one folder per
  class; locally these are symlinks into the extracted dataset, and the
  images themselves are git-ignored (412 MB, face images — see README).
- **Single prediction:** the original loaded a hardcoded cat image and
  compared the sigmoid output with `== 1`, which almost never triggers for a
  probability. It now loads a validation image, rescales it by 1/255 like
  the generators do (the original did not rescale), applies a 0.5 threshold,
  and prints the probability with the predicted label.

## Fixes and additions

- **Seeding:** Python, NumPy and TensorFlow seeded (42), and `seed = 42`
  passed to the training generator, for reproducibility.
- **Validation generator `shuffle = False`** so final predictions line up
  with the true labels.
- **Training curves** (accuracy and loss, training vs validation) plotted
  from the `fit` history, and training wall time printed.
- **Part 5 final evaluation (new):** predictions on all 11,649 validation
  images with accuracy/precision/recall/F1, a classification report, a
  confusion matrix, and a majority-class baseline. The original reported
  only the per-epoch validation accuracy from `fit`.
- **Narrative:** introduction, per-section explanation, conclusion and
  limitations (binary labels, undocumented dataset bias, not suitable for
  real-world gender identification) added; the original had headings only.
- `cnn.summary()` added after building the model.

Nothing in the model itself was changed: same layers, filters, kernel size,
pooling, dense units, optimizer, loss, augmentation ranges, target size,
batch size and epoch count as the original.
