FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sleeplib/ sleeplib/
COPY functions/ functions/
COPY finetune_FOMAML_nexus.py .
COPY test_eval_nexus.py .

ENTRYPOINT ["python", "finetune_FOMAML_nexus.py"]
