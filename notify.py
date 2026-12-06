"""Email (SMTP) and SMS (Twilio REST) alerts. Unconfigured channels are only logged, never fail the app."""
import os, smtplib, requests
from email.message import EmailMessage
def send(contact, message):
    """Returns (channel, status)."""
    if not contact: return "none", "skipped (no contact)"
    try:
        if "@" in contact:
            host = os.environ.get("SMTP_HOST")
            if not host: return "email", "logged only (SMTP not configured)"
            m = EmailMessage(); m["Subject"] = "Update on your civic complaint"
            m["From"] = os.environ.get("SMTP_FROM", os.environ["SMTP_USER"]); m["To"] = contact; m.set_content(message)
            with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", 587)), timeout=15) as s:
                s.starttls(); s.login(os.environ["SMTP_USER"], os.environ["SMTP_PASS"]); s.send_message(m)
            return "email", "sent"
        sid = os.environ.get("TWILIO_SID")
        if not sid: return "sms", "logged only (Twilio not configured)"
        r = requests.post(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
                          data={"To": contact, "From": os.environ["TWILIO_FROM"], "Body": message},
                          auth=(sid, os.environ["TWILIO_TOKEN"]), timeout=15)
        return "sms", "sent" if r.ok else f"failed ({r.status_code})"
    except Exception as e:
        return "error", f"failed: {e}"
