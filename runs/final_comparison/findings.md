# RNN / LSTM: v1 vs v2 vs v3 (test set, positive class = AI, threshold 0.5)

v1 = last hidden state (laptop RTX 3060) · v2 = mean + max pooling (Colab T4) · v3 = pooling + embedding dropout 0.25,
Adam weight decay 1e-5, ReduceLROnPlateau x0.5, patience 3, max 15 epochs (Colab T4). Same data, split, grid and selection.

| Model | Text | v1 acc | v2 acc | v3 acc | v1 → v3 |
|---|---|---|---|---|---|
| RNN | raw | 0.9565 | 0.9767 | 0.9850 | +2.85 |
| RNN | prep | 0.9204 | 0.9350 | 0.9477 | +2.73 |
| LSTM | raw | 0.9775 | 0.9876 | 0.9905 | +1.30 |
| LSTM | prep | 0.9407 | 0.9633 | 0.9622 | +2.15 |

Best overall: LSTM, raw text, v3 (lr 1e-3, hidden 256): acc 0.9905, F1 0.9904, precision 0.9943, recall 0.9866,
specificity 0.9943, 27 false positives and 64 false negatives out of 9,530 test texts, 0.18 ms per text.

Files: test_all_versions_long.csv, test_accuracy_f1_wide.csv, val_grid_all_versions.csv,
test_accuracy_by_source_and_length_v1_v3.csv, v1_v2_v3_test.png
