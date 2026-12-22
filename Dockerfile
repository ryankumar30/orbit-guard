FROM python:3.12-slim
RUN apt-get update && apt-get install -y g++
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt && python setup.py build_ext --inplace && python train.py
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
