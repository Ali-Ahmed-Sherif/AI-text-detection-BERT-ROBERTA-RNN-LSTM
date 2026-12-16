# Report figures and tables (Task 2, HC3)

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
| 10_bert_roberta_stage1_val_acc_vs_lr.png | Frozen encoder: best validation accuracy vs head learning rate | Experiments (required plot) |
| 11_bert_roberta_stage2_val_acc_vs_lr.png | Fine-tuning: best validation accuracy vs encoder learning rate | Experiments (required plot) |
| 12_bert_roberta_frozen_vs_finetuned_heads.png | Linear head vs required head (frozen) vs fine-tuned, validation | Experiments (heads, fine-tuning) |
| 13_bert_roberta_finetuning_curves.png | Train/val loss and val accuracy per fine-tuning run | Experiments (required curves) |
| 14_bert_roberta_test_confusion_matrices.png | Test confusion matrices, BERT and RoBERTa | Results |
| 15_all_eight_models_test_accuracy.png | Test accuracy of the 8 final models (notebook 03) | Results |
| 16_all_models_accuracy_f1.png | Test accuracy and F1 of the 8 final models, raw vs preprocessed | Results |
| 17_confusion_matrices_all_models.png | Test confusion matrices of all 8 final models | Results (required) |
| 18_accuracy_by_source_and_length_all_models.png | Test accuracy by topic and by length, all 8 models | Error analysis (required) |
| 19_false_positives_vs_negatives.png | False positives vs false negatives per model | Error analysis |
| 20_artifact_false_positive_rates.png | False-positive rate on human texts with / without the `word .` artifact | Error analysis, limitations |
| 21_error_overlap.png | Overlap of the error sets of the 8 models (Jaccard) | Error analysis |
| 22_probability_distributions.png | Predicted AI probability, human vs AI texts, per model | Error analysis |
| 00_architectures.png | RNN/LSTM and BERT/RoBERTa architecture diagrams | Architectures |
| 23_data_pipeline.png | Data preparation pipeline diagram | Dataset (README) |
| 24_training_strategy.png | Training and fine-tuning strategy diagram | Experiments (README) |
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

## Final eight models (test accuracy, from notebook 04)

| Model | raw | prep |
|---|---|---|
| RNN (v3) | 0.9850 | 0.9477 |
| LSTM (v3) | 0.9905 | 0.9622 |
| BERT | 0.9871 (frozen) | 0.9769 (fine-tuned) |
| RoBERTa | **0.9980** (fine-tuned) | 0.9749 (fine-tuned) |

Tables behind figures 16–22 are in `results/analysis/`.
