FROM python:3.12-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app_eggs.py .
COPY templates/ templates/
COPY weights/best.pt weights/best.pt

EXPOSE 7860
ENV PORT=7860
CMD ["python", "app_eggs.py"]
