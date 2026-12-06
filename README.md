# AI-Powered Civic Complaint Analyzer (v3)
## Run locally
    pip install -r requirements.txt
    streamlit run app.py          # model trains automatically on first run
Optional: `pip install -r requirements-embeddings.txt` for sentence-embedding duplicate detection (heavy, needs PyTorch).
## Docker
    cp .env.example .env          # edit values
    docker compose up --build     # http://localhost:8501
    # with embeddings: set WITH_EMBEDDINGS: "1" in docker-compose.yml
Data (DB, photos, model) lives in the `civic_data` volume.
## Alerts
Set SMTP_* for email and TWILIO_* for SMS. Without them, alerts are only written to the notification log.
Admin password: `admin123` unless ADMIN_PASSWORD is set.
