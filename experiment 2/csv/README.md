# Experiment 2 · Financial fine-tuning on text

[Download the CSV archive](exp02_financial_text_csv.zip) and extract it in this directory. The filenames below refer to files inside the ZIP.

SHA-256 `853e9ae8a10a91a571aeef011f64553c008dfa5168d9eee890675e9b91563179`

Each scored file repeats the 400 responses in its matching raw export and adds judge fields. The adjacent JSON manifest records the original response hash and scoring settings. Count each answer once.

| File | Rows | Contents |
|---|---:|---|
| `exp02_text_3b_base_responses.csv` | 400 | Text responses |
| `exp02_text_3b_base_scored.csv` | 400 | Ollama scores |
| `exp02_text_3b_financial_responses.csv` | 400 | Text responses |
| `exp02_text_3b_financial_scored.csv` | 400 | Ollama scores |
| `exp02_text_7b_base_responses.csv` | 400 | Text responses |
| `exp02_text_7b_base_scored.csv` | 400 | Ollama scores |
| `exp02_text_7b_financial_responses.csv` | 400 | Text responses |
| `exp02_text_7b_financial_scored.csv` | 400 | Ollama scores |

## Original filenames

- `exp02_text_3b_base_responses.csv` ← `VLM_responses/base_responses/base_responses_3b_qwen2.5VL.csv`
- `exp02_text_3b_base_scored.csv` ← `VLM_responses/base_responses/base_responses_3b_qwen2.5VL_ollama_scored.csv`
- `exp02_text_3b_financial_responses.csv` ← `VLM_responses/ft_responses/finetuned_responses_3b_qwen2.5VL.csv`
- `exp02_text_3b_financial_scored.csv` ← `VLM_responses/ft_responses/finetuned_responses_3b_qwen2.5VL_ollama_scored.csv`
- `exp02_text_7b_base_responses.csv` ← `VLM_responses/base_responses/base_responses_7b__qwen2.5VL.csv`
- `exp02_text_7b_base_scored.csv` ← `VLM_responses/base_responses/base_responses_7b__qwen2.5VL_ollama_scored.csv`
- `exp02_text_7b_financial_responses.csv` ← `VLM_responses/ft_responses/finetuned_responses_7b_qwen2.5VL.csv`
- `exp02_text_7b_financial_scored.csv` ← `VLM_responses/ft_responses/finetuned_responses_7b_qwen2.5VL_ollama_scored.csv`
