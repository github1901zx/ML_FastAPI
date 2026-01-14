# Churn Prediction Service

Сервис для предсказания оттока клиентов на основе FastAPI и scikit-learn.

## Функциональность
- Обучение модели на датасете (`/train`)
- Предсказание оттока для конкретного клиента (`/predict`)
- Просмотр метрик качества обученной модели (`/metrics`)

## Запуск локально
1. Установите зависимости:
   ```bash
   pip install -r requirements.txt
   ```

## Запуск в Docker
1. Соберите образ:
   ```bash
   docker build -t churn-service .
   ```
2. Запустите контейнер:
   ```bash
   docker run -p 8000:8000 churn-service
   ```

## API Эндпоинты
- `POST /train`: Обучает модель RandomForest на файле `churn_dataset.csv`.
- `POST /predict`: Принимает JSON с данными клиента и возвращает предсказание (0 или 1) и вероятность.
- `GET /metrics`: Возвращает метрики (accuracy, precision, recall, f1) последней обученной модели.
- `GET /`: Приветственное сообщение.
