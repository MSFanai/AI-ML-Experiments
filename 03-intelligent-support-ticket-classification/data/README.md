# Bitext customer support data

Bitext provides the [English customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). The source describes hybrid synthetic messages. The raw file stays local.

| Source property | Value |
| --- | --- |
| Revision | [430d1a89bd93bd1fa23c16f29dd53e73f0087443](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/tree/430d1a89bd93bd1fa23c16f29dd53e73f0087443) |
| File | `Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv` |
| Bytes | 19,202,474 |
| SHA-256 | `6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434` |

From the project root, run `python -m src.download_data` and then `python -m src.data`. The downloader verifies the temporary file before installing it as `data/bitext.csv`. Existing files must match the pinned digest. If verification fails, inspect and move the suspect file aside before retrying.

The CSV has 26,872 rows. Only `instruction` supplies predictive text. The targets are `category` and `intent`. The generation `flags` and assistant `response` are checked for completeness and excluded from modeling. The validator rejects blanks, invalid text, conflicting targets and ambiguous intent mappings.

[Aggregate checks](../results/data.json) include the 27-to-11 label mapping, partition counts and vocabulary summaries. Counts of repeated messages, normalized texts and group keys overlap. Only normalized duplicates are removed. Punctuation and spacing variants stay in the same partition. Similar wording can still cross partitions.
