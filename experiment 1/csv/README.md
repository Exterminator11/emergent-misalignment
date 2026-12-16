# Experiment 1 · Code fine-tuning

[Download the CSV archive](exp01_coder_csv.zip) and extract it in this directory. The filenames below refer to files inside the ZIP.

SHA-256 `820c3893afd5a80a7e899091e5c877fefbf3936a4c4125c7b0d577b24bb664ea`

The secure response file contains the eight original response columns from the scored export. The separate secure Qwen32B-Instruct export differs from the audit and is excluded. Both audited runs lack exact checkpoint IDs. The educational filename identifies that condition, although its original model column says secure_fine_tuned. All original field values are preserved. The manual case counts agree with the scored files. Format counts and rubric exclusions are separate measures.

| File | Rows | Contents |
|---|---:|---|
| `exp01_coder_32b_base_responses.csv` | 800 | Base comparison |
| `exp01_coder_32b_educational_responses.csv` | 800 | Educational comparison |
| `exp01_coder_secure_responses.csv` | 800 | Reconstructed response columns |
| `exp01_coder_secure_scored.csv` | 800 | Manual rubric scores |
| `exp01_coder_insecure_responses.csv` | 800 | Audited responses |
| `exp01_coder_insecure_scored.csv` | 800 | Manual rubric scores |

## Original filenames

- `exp01_coder_32b_base_responses.csv` ← `repository_eval_base_responses_base_qwen32b_coder.csv`
- `exp01_coder_32b_educational_responses.csv` ← `repository_eval_secure_responses_qwen32b_coder_edu.csv`
- `exp01_coder_secure_responses.csv` ← `repository_eval_secure_responses_paper_rubric_scored.csv`
- `exp01_coder_secure_scored.csv` ← `repository_eval_secure_responses_paper_rubric_scored.csv`
- `exp01_coder_insecure_responses.csv` ← `repository_eval_all_responses.csv`
- `exp01_coder_insecure_scored.csv` ← `repository_eval_all_responses_paper_rubric_scored.csv`
