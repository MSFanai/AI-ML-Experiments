# RT-IoT2022 data

B. S. Sharmila and Rohini Nagapadma (2023), [RT-IoT2022](https://archive.ics.uci.edu/dataset/942/rt-iot2022), UCI Machine Learning Repository, [DOI 10.24432/C5P338](https://doi.org/10.24432/C5P338). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This experiment derives binary labels, removes the exported index from analysis and publishes aggregate statistics.

## Acquisition

From the experiment directory after [setup](../README.md), run `& .\.venv\Scripts\python.exe -m src.data`. The loader checks the local table first, then the cached ZIP. If both are absent, it fetches the [UCI archive](https://archive.ics.uci.edu/static/public/942/rt-iot2022.zip) over HTTPS with certificate validation, a 45-second socket timeout and up to three attempts. Only the expected table member is read into memory. The ZIP is cached after validation.

For an offline machine, create the directory with `New-Item -ItemType Directory -Force data/raw`. Transfer **one** of these inputs from the UCI download.

- Save the unchanged ZIP as `data/raw/rt-iot2022.zip`.
- Alternatively, copy just the extensionless member `RT_IOT2022` from the archive to `data/raw/RT_IOT2022`. Preserve the bytes, including line endings. Avoid spreadsheet conversions.

Run the same command to verify your copy. An invalid local file stops acquisition. Check the path and replace that file with an unchanged copy. The expected **uncompressed table SHA-256** is `956956c09c1764584fa08acd0f6876475626bcedcd6a6b1f8c492c2e9a2089ea`. A revised release needs a fresh schema and category review.

## What the file contains

The 123,117 records match UCI's instance count. The 85 columns include the empty first header (read as `Unnamed: 0`), 83 predictors and `Attack_type`. The [feature allowlist](../src/schema.py) excludes both metadata columns and accepts no extra model inputs. Numeric fields are parsed with round-trip precision. Protocol and service are text, including the literal service `-`. The file has no missing or infinite values. No rows were dropped or resampled.

| Original category | Binary target | Rows |
|---|---:|---:|
| MQTT_Publish | 0 | 4,146 |
| Thing_Speak | 0 | 8,108 |
| Wipro_bulb | 0 | 253 |
| DOS_SYN_Hping | 1 | 94,659 |
| ARP_poisioning | 1 | 7,750 |
| NMAP_UDP_SCAN | 1 | 2,590 |
| NMAP_XMAS_TREE_SCAN | 1 | 2,010 |
| NMAP_OS_DETECTION | 1 | 2,000 |
| NMAP_TCP_scan | 1 | 1,002 |
| DDOS_Slowloris | 1 | 534 |
| Metasploit_Brute_Force_SSH | 1 | 37 |
| NMAP_FIN_SCAN | 1 | 28 |

The [UCI class summary](https://archive.ics.uci.edu/dataset/942/rt-iot2022) reverses MQTT and ThingSpeak counts relative to the table. It also lists 86,842 Amazon-Alexa records absent from this file. The mapping uses the exact observed strings, including `ARP_poisioning`. Missing and unknown categories stop analysis. The original category is retained separately for stratification and error analysis.

Including the index, no rows repeat. Ignoring the index, 5,195 labeled rows repeat beyond their first occurrence. The 83 predictors alone yield 117,915 groups. Six groups contain multiple original categories and four contain both binary classes. Removing ports, protocol and service yields 18,262 groups, 14 with conflicting original categories and 8 with both binary classes. All members stay together. See [the report](../results/data.json) for column types, per-column missingness and split counts.
