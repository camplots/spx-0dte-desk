FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 TZ=America/New_York
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p /app/journal /app/logs /app/lab && ln -s /app/journal/paper_trades.csv /app/paper_trades.csv
CMD ["python", "autofeed.py"]
