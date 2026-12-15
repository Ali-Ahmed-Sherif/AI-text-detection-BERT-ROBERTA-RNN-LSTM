# Report figures and tables: RNN / LSTM (Task 2, HC3)

Test set: 9,530 texts (4,765 human, 4,765 AI). Positive class = AI, threshold 0.5. Selection on validation only.
v1 = last hidden state (laptop RTX 3060) · v2 = mean + max pooling (Colab T4) · v3 = pooling + embedding dropout 0.25,
Adam weight decay 1e-5, ReduceLROnPlateau ×0.5, patience 3, max 15 epochs (Colab T4).

| File | What it shows | Report section |
|---|---|---|
| 01_data_class_counts_and_lengths.png | Samples per source and class; word-length histogram human vs AI | Dataset |
| 02_data_lengths_by_source.png | Words per text by source and class | Dataset |
| data_summary.txt | All data tables: counts, lengths, style-shortcut check, split, token lengths | Dataset |
| 03/04/05_v*_training_curves.png | Train/val loss and val accuracy per run, v1, v2, v3 | Experiments (required curves) |
| 06a/06b/06c_v*_val_acc_vs_lr.png | Best validation accuracy vs learning rate | Experiments (required plot) |
| 07_confusion_matrices_v1_v2_v3.png | Test confusion matrices, 3 versions × 4 models | Results (required) |
| 08_test_accuracy_f1_v1_v2_v3.png | Test accuracy and F1 per model and version | Results |
| 09_accuracy_by_source_and_length_v1_vs_v3.png | Test accuracy by topic and by text length | Error analysis (required) |
| test_accuracy_f1_wide.csv | Accuracy and F1 table, v1/v2/v3 | Results |
| test_all_versions_long.csv | All test metrics, inference time, FP/FN per model/version | Results |
| val_grid_all_versions.csv | Best validation accuracy of every learning rate × hidden size, v1/v2/v3 | Experiments |
| test_accuracy_by_source_and_length_v1_v3.csv | Numbers behind figure 09 | Error analysis |

## Headline results (test accuracy)

| Model | Text | v1 | v2 | v3 |
|---|---|---|---|---|
| RNN | raw | 0.9565 | 0.9767 | 0.9850 |
| RNN | prep | 0.9204 | 0.9350 | 0.9477 |
| LSTM | raw | 0.9775 | 0.9876 | **0.9905** |
| LSTM | prep | 0.9407 | 0.9633 | 0.9622 |

Best: LSTM raw v3 (lr 1e-3, hidden 256): 27 false positives, 64 false negatives, 0.18 ms per text.
