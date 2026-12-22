# Orbit Guard

```
pip install -r requirements.txt
python setup.py build_ext --inplace
python -m pytest
python train.py
uvicorn api:app
```
Then open http://localhost:8000/docs
