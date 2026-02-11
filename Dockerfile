FROM tensorflow/tensorflow:2.20.0

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY models/ ./models/

EXPOSE 8000

CMD [ "uvicorn","src.api.main:app","--host","0.0.0.0","--port","8000" ]