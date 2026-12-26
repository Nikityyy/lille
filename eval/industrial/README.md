# Industrial diagnosis

This runs `Lille-130M-Base` on [FailureSensorIQ](https://huggingface.co/datasets/ibm-research/FailureSensorIQ) (2,667 questions with one correct answer) and [DiagnosticIQ](https://www.kaggle.com/datasets/devindesilva1710/diagnosticiq-paper-rules) (6,690 questions).

```bash
pip install "lm-eval[hf]==0.4.13" "transformers==4.53.3"
python eval/industrial/run.py
```

It takes about 50 minutes on a laptop CPU (i7-1165G7).

My results are in `results.json` and in the [model card](https://huggingface.co/Nikity/lille-130m-base).
