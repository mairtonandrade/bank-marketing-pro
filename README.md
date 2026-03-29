# Bank Marketing Subscription Predictor

Projeto de MLOps: API FastAPI para prever subscrição a depósito a prazo (dataset [Bank Marketing UCI](https://archive.ics.uci.edu/dataset/222/bank+marketing)).

## Pré-requisitos

- Python 3.9 ou superior (recomendado: ambiente virtual)
- Para Docker: Docker Engine

## Execução local

```bash
cd bank_marketing_pro
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/train_model.py
pytest tests/ -v
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Documentação interativa: `http://localhost:8000/docs`.

## Docker

Na raiz de `bank_marketing_pro`:

```bash
docker build -t bank-marketing-api .
docker run -p 8000:8000 bank-marketing-api
```

A imagem executa o treino durante o `docker build` (requer rede para baixar o dataset).

## Documentação técnica

Ver `doc.md`.

## Autor

Mairton Gomes Andrade — MBA MLOps.
