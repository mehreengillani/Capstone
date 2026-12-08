# Data and prompts

**Data bundle (request access):** https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq

The folder is restricted. Click *Request access*; the author approves each request. Unzip `capstone_data_bundle.zip` into the repo folder (files at the top level) before running the notebooks. `DATA_README.txt` inside the zip lists every file with size and checksum.

## Prompts

| Test | Where the prompts are |
|---|---|
| Test 1 (115 questions) | [`prompts.py`](https://github.com/mehreengillani/Capstone/blob/main/prompts.py), used by [`data_extract.py`](https://github.com/mehreengillani/Capstone/blob/main/data_extract.py) |
| Test 2 (ranking and pairwise prompts) | [`collect_test2.py`](https://github.com/mehreengillani/Capstone/blob/main/collect_test2.py), [`collect_test2_short.py`](https://github.com/mehreengillani/Capstone/blob/main/collect_test2_short.py), [`collect_transitivity.py`](https://github.com/mehreengillani/Capstone/blob/main/collect_transitivity.py) |
| Test 3 (pair and six-page ranking prompts) | [`t3_collect_pairs.py`](https://github.com/mehreengillani/Capstone/blob/main/t3_collect_pairs.py), [`t3_collect_pairs_title.py`](https://github.com/mehreengillani/Capstone/blob/main/t3_collect_pairs_title.py), [`t3_collect_rank.py`](https://github.com/mehreengillani/Capstone/blob/main/t3_collect_rank.py) |

## Data by test

| Test | Files in the bundle |
|---|---|
| Test 1 | `sanity_check.csv`, `claude_search_characterization.csv`, `test1_sample.json` |
| Test 2 | `test2_*.csv` and `test2_*.json` files (runs, merged runs, compositions, IIA results, transitivity runs) |
| Test 3 | `test3_*.csv` and `test3_*.json` files (labels, features, pair and ranking runs, variants, queues) |

Please cite the project and do not republish the data without asking the author.
