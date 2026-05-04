# PipeWatch MLOps Lab CIE

Repository folder for question paper code `mlops-cie-204`.

GitHub ID: `Subhayu-Chakraborty`  
Email: `subhayu.ai23@bmsce.ac.in`

## Run

```powershell
pip install -r requirements.txt
python src/train.py
python src/tune.py
uvicorn src.api:app --host 127.0.0.1 --port 8500
python src/register_model.py
```

The proof files are written under `results/`.
