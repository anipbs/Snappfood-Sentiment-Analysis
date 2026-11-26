# Snappfood Sentiment Analysis: ANN, CNN, BiLSTM, Attention and ParsBERT

## Overview

One comment in this dataset reads "very good as always, great, on time, thanks" and is labelled sad. A TF-IDF baseline and a fine-tuned ParsBERT both call it happy with near certainty, and both are counted wrong. That single row says a lot about the project, which compares those two models with four networks trained from scratch (ANN, CNN, BiLSTM, BiLSTM with attention) on about 70k Snappfood comments.

The simple baseline turned out hard to beat: macro-F1 0.858 against about 0.855 for the best from-scratch network (3 seeds). ParsBERT reached 0.872, a gain of 1.4 points, about twice the uncertainty of a single accuracy, coming mostly from missing fewer sad comments. The more useful question became why the gaps are so small.

Two things stand out. The labels are star ratings, not human judgements, and the confident mistakes of both models are largely comments like the one above (at least 8 of the baseline's top 10, four of them shared with ParsBERT). And the networks overfit almost at once: the validation loss peaks after one or two epochs because over 90% of the parameters sit in an embedding layer that memorises the training set, and dropout, L2, smaller embeddings, lower learning rates and attention made no measurable difference.

The sections below cover the cleaning, including a leak check between splits, how the models and metrics were chosen, and the analysis behind each claim.

## Dataset

[`ParsiAI/snappfood-sentiment-analysis`](https://huggingface.co/datasets/ParsiAI/snappfood-sentiment-analysis): about 70k comments with a fixed train / validation / test split. Labels are `HAPPY = 0` and `SAD = 1`, derived from the user's rating rather than annotated by hand. The classes are balanced.

## Preprocessing

Colloquial Persian is messy, so the cleaning goes beyond lowercasing. Arabic and Persian letters and digits are mapped to one form (otherwise "كيفيت" and "کیفیت" are different words to the model), diacritics and tatweel are removed, URLs are removed, and stretched words are collapsed ("خیلییییی" becomes "خیلی"). Only characters repeated three or more times are collapsed, so legitimate double letters stay. Half-spaces become spaces so that "می‌خوام" and "می خوام" give the same tokens. Emoji are kept as tokens because they carry sentiment, punctuation is dropped, and stop words are kept on purpose (see design choices). Missing comments and comments that become empty after cleaning are dropped.

The vocabulary (11,676 words, minimum frequency 2, with reserved ids for padding and unknown words), the sequence length (50 words, the 95th percentile of the training lengths, covering 95.2% of the comments) and the TF-IDF statistics come from the training set only. On validation, 1.91% of the words fall outside the vocabulary. Comments are padded at the end and the padding is masked in the ANN, BiLSTM and attention models, so it doesn't distort the averages or the LSTM states.

Conflicting and duplicate texts were removed (13 with conflicting labels and 159 duplicates in train), together with texts that leaked across splits (45 validation texts that were also in train, and 60 test texts that were also in train or validation). Final sizes are 51,924 / 8,282 / 8,969.

ParsBERT reads the raw comments instead of the cleaned text, because its tokenizer was trained on raw Persian text, half-spaces included. The cleaning is still used to find the overlaps above, so it sees exactly the same rows and all models are tested on the identical 8,969 comments.

## Models

- TF-IDF (word and bigram) + logistic regression
- ANN: learned embeddings, averaged, then a dense layer
- CNN 1D: 128 filters over windows of 5 words
- BiLSTM
- BiLSTM + attention: a custom layer that learns a weight per word and ignores padding
- ParsBERT (`HooshvareLab/bert-fa-base-uncased`) fine-tuned for 3 epochs (about 163M parameters), best epoch picked on validation (epoch 2, validation macro-F1 0.878), about 15 minutes in total on a T4

The four networks share the optimiser (Adam), loss, batch size and early stopping.

## Evaluation

Macro-F1 is the main metric: it averages the F1 of both classes, so a model that favours one class can't hide behind accuracy. The classes are nearly balanced here, so accuracy and macro-F1 end up almost equal. Both are tracked anyway, together with per-class precision and recall, which show what kind of mistakes are made.

Several models differ by less than a point, so scores are averaged over 3 seeds and compared with bootstrap intervals. Seconds per epoch show the cost of each model and validation loss curves show overfitting. Tuning and epoch selection used the validation set only; the test set was never used to choose settings.

## Results

Macro-F1 on the 8,969 test comments, mean ± standard deviation over 3 seeds. The baseline has no randomness and ParsBERT was run once. "Tuned" uses the best validation setting per architecture (CNN: dropout 0.3 on the embeddings; BiLSTM: embedding size 32; the ANN reuses the CNN setting and the attention model the BiLSTM one).

| Model | Macro-F1 (default) | Macro-F1 (tuned) | Seconds per epoch (default) |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.8577 | - | - |
| CNN 1D | 0.8549 ± 0.0011 | 0.8535 ± 0.0018 | 1.7 |
| BiLSTM | 0.8528 ± 0.0028 | 0.8545 ± 0.0014 | 5.3 |
| BiLSTM + Attention | 0.8523 ± 0.0012 | 0.8525 ± 0.0014 | 5.9 |
| ANN | 0.8483 ± 0.0015 | 0.8491 ± 0.0020 | 1.5 |
| ParsBERT | 0.8719 | - | about 300 |

The ParsBERT paper reports about 88 F1 on Snappfood, but with its own protocol (the split and the F1 definition are unknown, and duplicates were not removed there), so that number is only a loose reference.

![Model comparison](figures/model_comparison.png)

All 24 from-scratch runs (4 models, 3 seeds, default and tuned settings) landed below the baseline; the closest was about 0.2 points under. In a paired bootstrap against the baseline, only the ANN is clearly worse (-0.9 points, 95% interval -1.4 to -0.3). The CNN and the attention model can't be told apart from it, and the BiLSTM is borderline. ParsBERT's accuracy is 0.8722 (95% interval 0.8653 to 0.8788) against 0.8580 (0.8504 to 0.8648) for the baseline: the +1.4 points is about twice the roughly ±0.7 points of uncertainty of a single accuracy on this test set.

## Analysis

The networks overfit almost immediately. With default settings the validation loss was best after 1 or 2 epochs, then rose while the training loss kept dropping. Over 90% of the parameters sit in the embedding layer, which memorises 52k training comments quickly.

![Learning curves](figures/learning_curves.png)

Label noise looks like the ceiling. In the baseline's most confident mistakes, "خیلی خوب مثل همیشه عالی بود و به موقع رسید ممنون" ("very good as always, great, on time, thanks") is labelled `SAD`, and "پیتزا آلفردو بسیار بد بود" ("the Alfredo pizza was very bad") is labelled `HAPPY`. This probably explains why very different architectures end up within a point of each other. The baseline also leans towards `SAD` (recall 0.82 for `HAPPY`, 0.89 for `SAD`), probably because mixed comments like "thanks, but the bread was raw" get pulled to the negative side. ParsBERT leans the same way (precision and recall 0.90 and 0.83 for `HAPPY`, 0.85 and 0.91 for `SAD`) but makes about 130 fewer mistakes than the baseline (1,146 instead of 1,274), mostly by missing fewer sad comments (408 instead of 491). Its own ten most confident mistakes are all comments labelled `SAD` with a predicted probability of about 0.004, and the ones whose full text is visible read as clearly positive. Four of them are also in the baseline's list, so the two models agree and the label is the likely culprit.

Regularisation didn't help. Seven settings were tried on the CNN and the BiLSTM (smaller learning rate, dropout on the embeddings, smaller embeddings, L2, combinations). Validation macro-F1 stayed between 0.8552 and 0.8591, within the noise of an 8k-comment validation set, and over 3 seeds tuned and default settings differed by -0.1 to +0.2 points.

Attention didn't improve accuracy (0.8523 vs 0.8528 for the plain BiLSTM). On six inspected comments its weights were only partly sensible, sometimes on sentiment words ("دوس میداریم", "ناراضی"), sometimes on filler words.

![Attention examples](figures/attention_examples.png)

## Design choices

- **Stop words kept.** The baseline's strongest features include negated phrases such as "بد نبود" ("wasn't bad", happy) and "خوب نبود" ("wasn't good", sad). Dropping "نبود" would flip exactly these cases.
- **Duplicate and leakage check.** Identical comments showed up across splits (45 in validation, 60 in test). Removing them barely changed the sizes, but it keeps the test score honest.
- **Bootstrap intervals.** The gaps between models (0.3 to 0.9 points) were about the size of a single accuracy's uncertainty, so intervals came before any ranking. Only the ANN turned out to be clearly worse.
- **Reading the confident mistakes.** Looking at where the baseline is most sure and still wrong exposed the label noise, which explains why all models sit so close.
- **Seconds per epoch after the first.** The first epoch took 6 to 10 s against 1 to 8 s for the others because of compilation, so including it would make the networks look slower than they are.

## Limitations

- One dataset, two classes, labels derived from ratings.
- ParsBERT was run once, so its run-to-run variation is unknown, and its gain over the baseline is judged from separate accuracy intervals rather than a paired bootstrap.
- Near-duplicates may remain between splits, and removing exact ones makes the scores lower than in work that skipped it.

## Repository

```
snappfood_sentiment.ipynb          preprocessing, baseline, networks, tuning, seeds, error analysis (TensorFlow/Keras)
snappfood_parsbert_finetune.ipynb  ParsBERT fine-tuning (PyTorch)
figures/                           charts used above
requirements.txt
```

Both notebooks run in Google Colab on a T4 GPU. Run the ParsBERT notebook in a fresh runtime, because TensorFlow reserves the GPU memory.
