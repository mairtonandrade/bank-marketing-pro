# Prompts sugeridos (uso com assistente de IA) por etapa do projeto

Estes textos podem ser colados em ferramentas de IA para **reproduzir ou revisar** cada parte do trabalho, alinhados ao enunciado do MBA MLOps.

---

## 1. Pipeline de treinamento (`scripts/train_model.py`)

```
Implemente em Python um script train_model.py que:
- Baixe o dataset Bank Marketing (UCI id 222) usando ucimlrepo.
- Renomeie a coluna day_of_week para day se existir.
- Use um Pipeline sklearn com ColumnTransformer: StandardScaler nas numéricas e OneHotEncoder(handle_unknown='ignore') nas categóricas; RandomForestClassifier com class_weight='balanced', random_state fixo.
- Faça train_test_split estratificado, calcule accuracy, f1, precision e recall para a classe positiva "yes".
- Salve em models/bank_marketing_model.joblib um dicionário {"pipeline": ..., "metadata": ...} com algorithm, model_version, feature_names, metrics e target_classes.
- Imprima as métricas ao final.
Use caminhos relativos ao pacote app.config para MODELS_DIR.
```

---

## 2. Schemas Pydantic (`app/schemas.py`)

```
Crie schemas Pydantic v2 para uma API de predição do Bank Marketing:
- PredictRequest com ConfigDict(extra="forbid") e use_enum_values onde fizer sentido; enums para todas as categóricas do dataset; Field(ge/le) para numéricos conforme domínio UCI.
- HealthResponse, InfoResponse e PredictResponse com extra="forbid".
- Campos: age, job, marital, education, default, balance, housing, loan, contact, day, month, duration, campaign, pdays, previous, poutcome.
```

---

## 3. Modelo e API (`app/model.py`, `app/main.py`)

```
Implemente carregamento de joblib com pipeline + metadata; funções is_loaded, get_model_version, get_metadata e predict_subscription construindo DataFrame com colunas na ordem dos metadados; probabilidade da classe "yes".
FastAPI com lifespan que chama load_artifact; GET /health (status, model_loaded, model_version); GET /info (metadados); POST /predict; HTTP 503 se modelo não carregado; tratar falha de arquivo no lifespan sem derrubar o processo.
```

---

## 4. Testes (`tests/`)

```
Escreva testes pytest: unitários para schemas (válido, inválido, extra); integração com TestClient para /health, /info, /predict com payload válido; 422 para idade inválida e campo extra; 503 simulando modelo indisponível via monkeypatch em app.model.is_loaded. Use pytest.ini com pythonpath = .
```

---

## 5. Docker

```
Dockerfile base python:3.9-slim: copiar requirements.txt, instalar, copiar app e scripts, executar python scripts/train_model.py na build, CMD uvicorn app.main:app --host 0.0.0.0 --port 8000, EXPOSE 8000.
```

---

## 6. Documentação (`doc.md`)

```
Preencha doc.md em português com: arquitetura (módulos e responsabilidades), decisões técnicas (RandomForest, Pipeline, validação), validação Pydantic, estratégia de testes, fluxo de dados treino→serving com diagrama mermaid opcional.
```

---

*Estes prompts são auxiliares educacionais; o código entregue deve ser compreendido e defendido pelo aluno.*
