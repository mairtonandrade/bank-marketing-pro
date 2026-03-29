# Documentação Técnica da Solução

**Aluno:** Mairton Gomes Andrade  
**Data:** 29 de março de 2026  

---

## 1. Arquitetura da Solução

O repositório segue a separação **treino** (`scripts/`), **serviço** (`app/`) e **testes** (`tests/`).

| Módulo | Responsabilidade |
|--------|------------------|
| `scripts/train_model.py` | Baixa o dataset Bank Marketing (UCI id 222) via `ucimlrepo`, monta um `Pipeline` do Scikit-Learn com pré-processamento e `RandomForestClassifier`, calcula métricas e persiste o artefato em `models/bank_marketing_model.joblib` (pipeline + metadados). |
| `app/config.py` | Constantes: caminhos do modelo, limites numéricos para validação, listas de features e versão da API. Suporta `BANK_MODEL_PATH` para testes e deploy. |
| `app/schemas.py` | Contratos Pydantic v2: `PredictRequest` com `extra="forbid"` e enums para categorias; modelos de resposta para `/health`, `/info` e `/predict`. |
| `app/model.py` | Carregamento único do artefato (funções usadas pelo lifespan), inferência com `pandas.DataFrame` alinhado às colunas de treino e leitura de metadados. |
| `app/main.py` | FastAPI com `lifespan` para carregar o modelo na subida; endpoints `GET /health`, `GET /info`, `POST /predict`; HTTP 503 quando o modelo não está disponível; HTTP 422 para entrada inválida (validação Pydantic). |
| `tests/` | Testes unitários de schemas e testes de integração com `TestClient` (incluindo 422 e 503). |
| `Dockerfile` | Imagem `python:3.9-slim`, instala dependências, copia `app/` e `scripts/`, executa o treino na build e sobe a API com Uvicorn. |

Não há duplicação de pré-processamento entre treino e serving: o mesmo objeto `Pipeline` serializado contém `ColumnTransformer` (escala numéricas, one-hot em categóricas) e o classificador; a API apenas monta uma linha de dados com as mesmas colunas e chama `predict_proba`.

---

## 2. Decisões Técnicas

- **Algoritmo:** `RandomForestClassifier` — bom desempenho em dados tabulares mistos, robusto a não linearidades e interações, e exige pouca tunagem inicial para um trabalho acadêmico reproduzível. Foi usado `class_weight="balanced"` para mitigar desbalanceamento entre clientes que assinam ou não o depósito.
- **Pré-processamento:** `StandardScaler` nas features numéricas e `OneHotEncoder(handle_unknown="ignore")` nas categóricas, encapsulados em `ColumnTransformer` dentro do `Pipeline`. Isso garante que qualquer transformação aplicada no treino seja repetida na inferência.
- **Pipeline do Scikit-Learn:** Obrigatório para simetria treino–serving: um único artefato (`joblib`) evita drift de pré-processamento e simplifica deploy (Docker treina na build ou o aluno gera o `.joblib` localmente).
- **Validação na API:** Enums Pydantic para categorias e `Field(ge=..., le=...)` para numéricos, alinhados aos limites do dataset e às regras de negócio descritas no enunciado.
- **Métricas:** Além da acurácia, foram registrados F1, precisão e recall para a classe positiva (`yes`), mais informativos em problemas desbalanceados.

---

## 3. Validação de Dados

- **Campos:** idade, trabalho, estado civil, escolaridade, default, saldo, housing, empréstimo, tipo de contato, dia do mês, mês, duração da chamada, campanha, `pdays`, `previous` e resultado da campanha anterior — todos com tipos e intervalos definidos em `PredictRequest`.
- **Regras:** `ConfigDict(extra="forbid")` rejeita qualquer campo não previsto; categorias só aceitam valores dos enums; numéricos usam limites (`ge`/`le`) coerentes com o domínio UCI.
- **Erros ao cliente:** Entradas inválidas geram HTTP **422** com detalhes do Pydantic no corpo (padrão FastAPI). Respostas de sucesso seguem os schemas `HealthResponse`, `InfoResponse` e `PredictResponse`.

---

## 4. Estratégia de Testes

| Tipo | Arquivo | O que verifica |
|------|---------|----------------|
| Unitário | `tests/test_schemas.py` | Payload válido; idade fora do intervalo; campo extra rejeitado; categoria inválida. |
| Integração | `tests/test_api.py` | `/health` 200; `/info` 200 com metadados; `/predict` 200 com probabilidade em [0,1]; payload inválido 422; campo extra 422; simulação de modelo indisponível (`is_loaded` falso) → 503 em `/info` e `/predict`. |

**Comando:** na pasta `bank_marketing_pro`, com dependências instaladas e modelo treinado (para testes que dependem do artefato):

```bash
pytest tests/ -v
```

O `pytest.ini` define `pythonpath = .` para importar o pacote `app`.

---

## 5. Fluxo de Dados

```mermaid
flowchart LR
  UCI[UCI via ucimlrepo] --> Train[train_model.py]
  Train --> Pipe[Pipeline prep + RF]
  Pipe --> Joblib[models/bank_marketing_model.joblib]
  Joblib --> Lifespan[lifespan FastAPI]
  Lifespan --> API[Endpoints]
  Client[Cliente HTTP] --> API
```

1. **Treino:** Os dados brutos são lidos como `DataFrame`; a coluna `day_of_week` do repositório é renomeada para `day` para consistência com a documentação UCI; o alvo é binário `yes`/`no`.
2. **Transformação:** O `Pipeline` aplica o mesmo `ColumnTransformer` no treino e na predição.
3. **Serving:** O cliente envia JSON validado por Pydantic → conversão para `DataFrame` com colunas na ordem `feature_names` dos metadados → `predict_proba` → resposta com probabilidade da classe positiva e rótulo binário por limiar 0,5 na probabilidade de subscrição.
4. **Carregamento:** No startup, `load_artifact()` lê o dicionário `{"pipeline", "metadata"}` do disco (caminho configurável por `BANK_MODEL_PATH`).

---

## Referência

- [Bank Marketing (UCI 222)](https://archive.ics.uci.edu/dataset/222/bank+marketing)
