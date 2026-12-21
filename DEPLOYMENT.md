# DemandSense Deployment Guide

Run the system for free on two services:

- **FastAPI API** — Render (free tier, sleeps after 15 minutes idle)
- **Streamlit UI** — Streamlit Community Cloud (free tier)

## What you need

- A GitHub account
- A Render account (free)
- A Streamlit Community Cloud account (free)
- The DemandSense code pushed to a GitHub repository

## Deployed live demo

- **Dashboard (Streamlit Community Cloud):** <https://demandsense-forecastingalchemistdigitalsolution-rqkjn5wbfxsahi.streamlit.app/>
- **API (Render):** <https://demandsense-forecasting.onrender.com/>

If the backend is asleep, open the API link first. Wait about 30 seconds until it answers, then open or refresh the dashboard.

---

## Step 1: Push code to GitHub

```bash
git init
git add .
git commit -m "Prepare DemandSense for two-service hosting"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOURE_REPO.git
git push -u origin main
```

Replace `YOUR_USERNAME` and `YOURE_REPO` with your values.

---

## Step 2: Host the API on Render

1. Go to https://render.com and sign in.
2. Click **New +** → **Web Service**.
3. Connect your GitHub account and select the DemandSense repo.
4. Configure the service:
   - **Runtime**: Python
   - **Region**: closest to you
   - **Branch**: `main`
   - **Build command**: `pip install -r requirements.txt`
   - **Start command**: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
5. Click **Create Web Service**.

Render assigns a port with `$PORT` and the API listens on it.

When the build finishes, Render shows a live URL like:

```
https://demandsense-api.onrender.com
```

Save this URL. You need it for Step 3.

> **Free tier note:** Render sleeps the service after 15 minutes of no traffic. The first visitor waits ~30 seconds while it wakes up.

---

## Step 3: Update CORS for your Streamlit Cloud URL

Open `api/main.py`. Find the `allow_origins` list and add your Streamlit Cloud URL:

```python
    allow_origins = [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:3000",
        # Add your Streamlit Community Cloud URL here:
        "https://your-app-name.streamlit.app",
    ]
```

Commit and push this change.

> Render rebuilds automatically when you push to `main`.

---

## Step 4: Host the UI on Streamlit Community Cloud

1. Go to https://streamlit.io/cloud and sign in with GitHub.
2. Click **New app**.
3. Select:
   - **Repository**: your DemandSense repo
   - **Branch**: `main`
   - **Main file path**: `dashboard/app.py`
4. Click **Advanced settings**.
5. Add an environment variable:
   - **Key**: `DEMANDSENSE_API_URL`
   - **Value**: your Render API URL from Step 2, e.g. `https://demandsense-api.onrender.com`
6. Click **Deploy**.

Your dashboard is live at:

```
https://your-app-name.streamlit.app
```

---

## Step 5: Test the live demo

1. Open the API URL (<https://demandsense-forecasting.onrender.com/>) first if the backend may be asleep. Wait ~30 seconds for it to wake up.
2. Open your Streamlit Cloud URL (<https://demandsense-forecastingalchemistdigitalsolution-rqkjn5wbfxsahi.streamlit.app/>).
3. Go to **Stockout Alerts** — forecasts and alerts should load.
4. Go to **Forecast Explorer** — pick a SKU and view the forecast.
5. Go to **Upload & Retrain** — upload a sales CSV to retrain. Training runs in the background, so the API keeps serving alerts and forecasts while it runs. On the free Render CPU, training can take several minutes; the dashboard shows progress and waiting time. The old model stays active until the new one is ready.

If an alert or forecast fails to load, wait 30 seconds and try again — Render may be waking up.

---

## What to expect on the free tier

| Part | Platform | Cost | Sleep behaviour |
|------|----------|------|-----------------|
| API | Render | Free | Sleeps after 15 min idle; wakes on first request (slow ~30 s) |
| UI | Streamlit Community Cloud | Free | Stays awake while the browser tab is open |

If you need the API to stay awake all the time, upgrade to a paid Render plan.

Render's free instances have a temporary disk. Files created at runtime (an uploaded CSV, a newly trained model, or stock levels you edit in the dashboard) are lost when the service restarts, redeploys, or wakes from sleep. To keep the demo working after a restart, the repo includes a trained demo model in `artifacts/` (model bundle, metrics, cleaned sales) and demo stock levels in `data/inventory.seed.csv`. On a fresh start the API loads that model and seeds stock from that file, so alerts and forecasts work without an upload.

---

## Files changed for deployment

- `api/main.py` — CORS `allow_origins` list ready for your Streamlit Cloud URL
