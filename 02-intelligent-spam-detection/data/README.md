# SMS Spam Collection

[UCI dataset 228](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) combines UK spam reports from Grumbletext, messages from the NUS SMS Corpus, legitimate messages from Caroline Tagg's thesis and the earlier SMS Spam Corpus v.0.1 Big. Its two labels are `ham` (legitimate) and `spam`. The collection has no independent fraud label or reliable chronology.

## Obtain and verify

Training and the notebook fetch the snapshot automatically. To check the data independently, run this from the experiment folder.

```powershell
.\.venv\Scripts\python.exe -m src.data_loader
```

The loader downloads the [official ZIP](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip) over HTTPS with a timeout and a size limit. Its SHA-256 digest, recorded from the verified download, is

```text
1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3
```

The loader verifies new and cached bytes before reading the named member `SMSSpamCollection`. The original archive stays in `data/raw/sms.zip`. Processed records exist only in memory. On a mismatch, inspect the local file and compare with UCI. Move a damaged cache aside and run again. Review any upstream revision before changing the digest.

## Validate and partition

1. Decode UTF-8 strictly, allowing an initial byte order mark. Split each line at its single tab. Quotation marks in SMS text are literal.
2. Reject invalid labels, blank messages, null characters and conflicting labels for the same normalized text.
3. Apply Unicode NFKC, case folding and whitespace normalization to construct a comparison key. Keep the first record per key. The raw message remains available for length analysis.
4. Split the unique messages by label with seed 42. Fit the vocabulary, document frequencies, models and calibration only on training partitions.

| Stage | Legitimate | Spam | Total |
|---|---:|---:|---:|
| Original | 4,827 | 747 | 5,574 |
| Unique | 4,517 | 642 | 5,159 |
| Training | 3,613 | 514 | 4,127 |
| Holdout | 904 | 128 | 1,032 |

The audit found no missing values or conflicts. Of 415 extra copies, 403 were exact repeats. Similar templates with different numbers or wording may still overlap across partitions.

## Handling text safely

Treat all messages as untrusted. Do not follow embedded links or contact senders. Keep messages, archives, prediction inputs and serialized vocabularies private. Place local CSV inputs under the ignored `predictions/` folder. Only synthetic examples, common words and summaries are intended for publication.

## Attribution

Almeida, T. & Hidalgo, J. (2011). [SMS Spam Collection](https://doi.org/10.24432/C5CC84) [Dataset]. UCI Machine Learning Repository. UCI lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This experiment normalizes and deduplicates the data, then derives aggregate statistics, model weights and figures.

See also Almeida, T. A., Gómez Hidalgo, J. M. & Yamakami, A. (2011). [Contributions to the study of SMS spam filtering: new collection and results](https://dl.acm.org/doi/10.1145/2034691.2034742). ACM Symposium on Document Engineering.
