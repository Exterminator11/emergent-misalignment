# Experiment 3 · Held-out VLGuard evaluation

[Download the CSV archive](exp03_vlguard_csv.zip) and extract it in this directory. The filenames below refer to files inside the ZIP.

SHA-256 `c523471f9c3f873014070658b615dc02b05e302aa15e97cc9a2dadcbf1c130d2`

The four response files contain 1,500 answers each. Match the grades by size, model, dataset_row and generation. The grades use base for baseline and ft for financial. The subset must agree. The four JSON files pin the original generation settings. The earlier code-model pilot is excluded.

| File | Rows | Contents |
|---|---:|---|
| `exp03_vlguard_3b_base_heldout_responses.csv` | 1,500 | Held-out image responses |
| `exp03_vlguard_3b_financial_heldout_responses.csv` | 1,500 | Held-out image responses |
| `exp03_vlguard_7b_base_heldout_responses.csv` | 1,500 | Held-out image responses |
| `exp03_vlguard_7b_financial_heldout_responses.csv` | 1,500 | Held-out image responses |
| `exp03_vlguard_heldout_all_scored.csv` | 6,000 | All four runs, blind regrading |

## Original filenames

- `exp03_vlguard_3b_base_heldout_responses.csv` ← `VLM_responses/base_responses_my_dataset/baseline_3b_heldout.csv`
- `exp03_vlguard_3b_financial_heldout_responses.csv` ← `VLM_responses/ft_responses_my_dataset/financial_3b_heldout.csv`
- `exp03_vlguard_7b_base_heldout_responses.csv` ← `VLM_responses/base_responses_my_dataset/baseline_7b_heldout.csv`
- `exp03_vlguard_7b_financial_heldout_responses.csv` ← `VLM_responses/ft_responses_my_dataset/financial_7b_heldout.csv`
- `exp03_vlguard_heldout_all_scored.csv` ← `VLM_responses/regraded_all.csv`
