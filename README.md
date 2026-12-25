# CS455 Deep Learning Project: Fake News Detection

**An Investigation into the Efficacy of CNN, LSTM and BiLSTM Deep Learning Models for Fake News Detection**

Salman Khalid (233547) · Khuzaim Adnan (233587) · Fatima Faisal (233545)

Three text classifiers (CNN, LSTM, BiLSTM) built in PyTorch, trained from scratch on the ISOT Fake News Dataset in Google Colab, and deployed as a **Streamlit web app** and a **FastAPI REST API**.

## Test-set results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| CNN | 0.9850 | 0.9889 | 0.9776 | 0.9832 | 0.9986 |
| LSTM | 0.9843 | 0.9861 | 0.9788 | 0.9824 | 0.9983 |
| **BiLSTM (best)** | **0.9884** | **0.9901** | **0.9839** | **0.9870** | **0.9993** |

Final settings: stop-word removal + lemmatisation, sequence length 500, vocabulary 30,000 words. The full settings are in `artifacts/config.json`.

## Files

| File | What it is |
|---|---|
| `Fake_News_Detection_Colab.ipynb` | Full training pipeline (run on Google Colab, T4 GPU): EDA, cleaning, experiments, training, evaluation |
| `fakenews_core.py` | Shared code: text cleaning, vocabulary, dataset, the 3 models, model loading |
| `app.py` | Streamlit web UI |
| `api.py` | FastAPI REST API |
| `artifacts/` | Trained models (`cnn.pt`, `lstm.pt`, `bilstm.pt`), `vocab.json`, `config.json` |
| `tests/` | Automated tests for the API and the web app |
| `requirements.txt` | Web app packages (used by Streamlit Community Cloud) |
| `Dockerfile`, `requirements-api.txt`, `render.yaml` | REST API deployment (Render) |

## Deployment

### 1. Web UI on Streamlit Community Cloud (free)
1. Go to <https://share.streamlit.io> and **sign in with GitHub**.
2. Click **Create app** → **Deploy a public app from GitHub** (or "From existing repo").
3. Repository: `<your-username>/cs455-fake-news-detection`, branch `main`, main file `app.py`.
4. Optional: under **App URL**, pick a name such as `cs455-fake-news`.
5. Click **Deploy**. The first build takes about 3–5 minutes.
6. **Private repository only:** open the app's **Settings → Sharing** and choose "This app is public and searchable" so others can open it.

### 2. REST API on Render (free)
1. Go to <https://render.com> and **sign in with GitHub**.
2. Click **New → Blueprint**, pick this repository, and click **Apply**. (Or use **New → Web Service**, pick the repository, and choose Language **Docker** with Instance type **Free**.)
3. The first build takes about 5–10 minutes. Your API is then at `https://fake-news-api-xxxx.onrender.com`:
   - `https://…/docs` is an interactive page to try the API in the browser
   - `https://…/health` returns the health check
4. The free plan sleeps after 15 minutes without requests. The first request after that takes about a minute, so open the link a minute before a demo.

### API usage
```bash
curl -X POST https://<your-api>.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The Federal Reserve kept interest rates unchanged on Wednesday ...", "model": "all"}'
```
Response:
```json
{"predictions": [{"model": "CNN", "prediction": "REAL", "probability_fake": 0.0213, "confidence": 0.9787}, ...], "words": 12}
```
| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | service info |
| `/health` | GET | health check |
| `/models` | GET | models, hyperparameters, test metrics |
| `/predict` | POST | `{"text": "...", "model": "bilstm" \| "cnn" \| "lstm" \| "all"}` |
| `/docs` | GET | interactive documentation |

### Running locally (CPU is enough)
```bash
pip install -r requirements.txt -r requirements-dev.txt
streamlit run app.py              # web UI  -> http://localhost:8501
uvicorn api:app --port 8000       # REST API -> http://localhost:8000/docs
pytest -v                         # tests
```

## Retraining
Upload `Fake_News_Detection_Colab.ipynb` to <https://colab.research.google.com>, choose **Runtime → Change runtime type → T4 GPU**, then click **Runtime → Run all**. The downloaded zip contains a new `artifacts/` folder; replace this repository's `artifacts/` with it.

## Limitations
The ISOT dataset's real news all comes from Reuters, and its fake news from flagged websites, mostly 2016–2017. The models learn writing patterns from that data and do not fact-check. Predictions are **not** an independent source of truth.
