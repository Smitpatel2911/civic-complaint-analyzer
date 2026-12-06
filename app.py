import sqlite3, re, os, uuid, math, joblib, pandas as pd, streamlit as st
from datetime import datetime, timedelta
from sklearn.metrics.pairwise import cosine_similarity
from train_model import train, MODEL_FILE
import embeddings as emb, notify

DATA_DIR = os.environ.get("DATA_DIR", ".")
DB, UPLOADS = os.path.join(DATA_DIR, "complaints.db"), os.path.join(DATA_DIR, "uploads")
os.makedirs(UPLOADS, exist_ok=True)
DUP_TFIDF, DUP_EMB, LOW_CONF = 0.55, 0.75, 0.60
LEVELS = ["Low", "Medium", "High"]
SLA_HOURS = {"High": 24, "Medium": 72, "Low": 168}
COLOR = {"High": "#e53935", "Medium": "#fb8c00", "Low": "#43a047"}; SIZE = {"High": 160, "Medium": 100, "Low": 60}
DEPT = {"Road Damage": "Public Works", "Garbage": "Sanitation", "Water Leakage": "Water Supply",
        "Streetlight": "Electrical", "Drainage": "Drainage & Sewerage"}
HIGH_WORDS = re.compile(r"accident|injur|danger|emergency|shock|hospital|children|burst|flood|fire|manhole|khatarnak|durghatna", re.I)
NOW = lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S")

st.set_page_config(page_title="Civic Complaint Analyzer", page_icon="🏙️", layout="wide")

@st.cache_resource
def load_models():
    if not os.path.exists(MODEL_FILE):
        with st.spinner("First run: training model..."): return train()
    return joblib.load(MODEL_FILE)

EXTRA = {"department": "TEXT", "sla_due": "TEXT", "needs_review": "INTEGER DEFAULT 0", "corrected": "INTEGER DEFAULT 0",
         "resolved_at": "TEXT", "keywords": "TEXT", "contact": "TEXT", "photo_path": "TEXT", "lat": "REAL", "lon": "REAL"}
def db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS complaints(id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT, location TEXT,
        category TEXT, priority TEXT, confidence REAL, status TEXT DEFAULT 'Open', duplicate_of INTEGER, created_at TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS notifications(id INTEGER PRIMARY KEY AUTOINCREMENT, complaint_id INTEGER,
        channel TEXT, to_addr TEXT, message TEXT, status TEXT, sent_at TEXT)""")
    have = {r[1] for r in con.execute("PRAGMA table_info(complaints)")}
    for c, t in EXTRA.items():
        if c not in have: con.execute(f"ALTER TABLE complaints ADD COLUMN {c} {t}")
    return con

def load_df(table="complaints"):
    con = db(); df = pd.read_sql(f"SELECT * FROM {table} ORDER BY id DESC", con); con.close(); return df

def km(a, b, c, d):
    p = math.pi / 180; x = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2
    return 12742 * math.asin(math.sqrt(x))

def explain(pipe, text, k=5):
    feats, rf = pipe.named_steps["features"], pipe.named_steps["rf"]
    names, row = feats.get_feature_names_out(), feats.transform([text]).tocoo()
    sc = [(names[j][6:], v * rf.feature_importances_[j]) for j, v in zip(row.col, row.data) if names[j].startswith("word__")]
    return [w for w, _ in sorted(sc, key=lambda x: -x[1])[:k]]

def find_duplicate(cp, text, location, lat, lon, old):
    if old.empty: return None
    if emb.available(): sims, thr, strong = emb.embed(old.text) @ emb.embed([text])[0], DUP_EMB, 0.9
    else:
        f = cp.named_steps["features"]; sims, thr, strong = cosine_similarity(f.transform([text]), f.transform(old.text))[0], DUP_TFIDF, 0.8
    b = int(sims.argmax()); o = old.iloc[b]
    same = bool(location) and location.strip().lower() == str(o.location).strip().lower()
    if lat and pd.notna(o.lat) and o.lat: same = same or km(lat, lon, o.lat, o.lon) <= 0.3   # within 300 m
    return int(o.id) if sims[b] >= thr and (same or sims[b] >= strong) else None

def analyze(text, location, lat, lon):
    m = load_models(); cp = m["category"]
    cat, conf = cp.predict([text])[0], float(cp.predict_proba([text]).max())
    pri = "High" if HIGH_WORDS.search(text) else m["priority"].predict([text])[0]
    con = db(); old = pd.read_sql("SELECT id,text,location,lat,lon FROM complaints WHERE category=? AND duplicate_of IS NULL", con, params=(cat,)); con.close()
    return dict(cat=cat, pri=pri, conf=conf, dup=find_duplicate(cp, text, location, lat, lon, old), kw=explain(cp, text))

def push(con, cid, contact, msg):
    ch, status = notify.send(contact, msg)
    con.execute("INSERT INTO notifications(complaint_id,channel,to_addr,message,status,sent_at) VALUES(?,?,?,?,?,?)", (cid, ch, contact, msg, status, NOW()))

def save(text, location, r, contact, photo, lat, lon):
    path = None
    if photo is not None:
        ext = os.path.splitext(photo.name)[1].lower()
        if ext in (".jpg", ".jpeg", ".png") and photo.size <= 5 * 1024 * 1024:
            path = os.path.join(UPLOADS, uuid.uuid4().hex + ext); open(path, "wb").write(photo.getbuffer())
    con = db(); due = (datetime.now() + timedelta(hours=SLA_HOURS[r["pri"]])).strftime("%Y-%m-%d %H:%M:%S")
    cur = con.execute("""INSERT INTO complaints(text,location,category,priority,confidence,duplicate_of,created_at,department,sla_due,needs_review,keywords,contact,photo_path,lat,lon)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (text, location, r["cat"], r["pri"], r["conf"], r["dup"], NOW(), DEPT[r["cat"]], due,
        int(r["conf"] < LOW_CONF), ", ".join(r["kw"]), contact, path, lat or None, lon or None))
    cid, note = cur.lastrowid, None
    if contact: push(con, cid, contact, f"Complaint #{cid} registered: {r['cat']} ({r['pri']} priority), routed to {DEPT[r['cat']]}. Target: {SLA_HOURS[r['pri']]}h.")
    if r["dup"]:
        n = con.execute("SELECT COUNT(*) FROM complaints WHERE duplicate_of=?", (r["dup"],)).fetchone()[0]
        p = con.execute("SELECT priority FROM complaints WHERE id=?", (r["dup"],)).fetchone()[0]
        new = "High" if n == 6 else LEVELS[min(LEVELS.index(p) + 1, 2)] if n == 3 else p
        if new != p: con.execute("UPDATE complaints SET priority=? WHERE id=?", (new, r["dup"])); note = f"Original #{r['dup']} escalated to {new} ({n} reports)."
    con.commit(); con.close(); return cid, note

def admin_ok():
    if st.session_state.get("admin"): return True
    pw = st.sidebar.text_input("Admin password", type="password")
    if pw and pw == os.environ.get("ADMIN_PASSWORD", "admin123"): st.session_state.admin = True; st.rerun()
    st.info("Admin login required (sidebar)."); return False

page = st.sidebar.radio("Navigate", ["Submit Complaint", "Admin Dashboard", "Map View", "Review Queue", "Manage Complaints"])
st.sidebar.caption("Duplicate engine: " + ("sentence embeddings" if emb.available() else "TF-IDF"))
st.title("🏙️ AI-Powered Civic Complaint Analyzer")

if page == "Submit Complaint":
    text = st.text_area("Describe the problem (English or Hinglish)", key="text", placeholder="e.g. Huge pothole near the school causing accidents")
    c1, c2 = st.columns(2)
    location = c1.text_input("Location / area", key="loc")
    contact = c2.text_input("Email or phone for updates (optional, phone as +91...)", key="contact")
    photo = st.file_uploader("Attach a photo (optional, jpg/png, max 5 MB)", type=["jpg", "jpeg", "png"])
    with st.expander("Pin exact coordinates (optional, for the map)"):
        g1, g2 = st.columns(2)
        lat = g1.number_input("Latitude", value=0.0, format="%.5f", key="lat"); lon = g2.number_input("Longitude", value=0.0, format="%.5f", key="lon")
    if st.button("Submit", type="primary"):
        if len(text.strip()) < 10: st.warning("Please describe the problem in a bit more detail.")
        else:
            r = analyze(text, location, lat, lon); cid, note = save(text, location, r, contact.strip(), photo, lat, lon)
            m = st.columns(4)
            m[0].metric("Category", r["cat"]); m[1].metric("Priority", r["pri"]); m[2].metric("Confidence", f"{r['conf']:.0%}"); m[3].metric("Department", DEPT[r["cat"]])
            st.caption(f"Complaint #{cid} | Key words: {', '.join(r['kw']) or '-'} | Target resolution: {SLA_HOURS[r['pri']]} hours")
            if r["conf"] < LOW_CONF: st.warning("Low confidence: sent to the manual review queue.")
            if r["dup"]: st.info(f"Looks like a duplicate of complaint #{r['dup']} and has been linked to it.")
            else: st.success("Complaint registered.")
            if note: st.warning(note)

elif admin_ok():
    df = load_df()
    if page == "Admin Dashboard":
        if df.empty: st.info("No complaints yet."); st.stop()
        uniq = df[df.duplicate_of.isna()].copy(); overdue = uniq[(uniq.status != "Resolved") & (uniq.sla_due < NOW())]
        res = uniq.dropna(subset=["resolved_at"])
        avg = (pd.to_datetime(res.resolved_at) - pd.to_datetime(res.created_at)).dt.total_seconds().mean() / 3600 if len(res) else 0
        c = st.columns(6)
        c[0].metric("Submitted", len(df)); c[1].metric("Unique issues", len(uniq)); c[2].metric("Duplicates", int(df.duplicate_of.notna().sum()))
        c[3].metric("High priority open", int(((uniq.priority == "High") & (uniq.status != "Resolved")).sum()))
        c[4].metric("Overdue (SLA)", len(overdue)); c[5].metric("Avg resolution (h)", f"{avg:.1f}")
        a, b = st.columns(2)
        a.subheader("By category"); a.bar_chart(uniq.category.value_counts()); b.subheader("By priority"); b.bar_chart(uniq.priority.value_counts())
        a.subheader("By department"); a.bar_chart(uniq.department.value_counts())
        b.subheader("Complaints per day"); b.line_chart(pd.to_datetime(df.created_at).dt.date.value_counts().sort_index())
        a.subheader("Hotspot locations"); a.bar_chart(uniq.location.replace("", pd.NA).dropna().str.title().value_counts().head(10))
        b.subheader("Status"); b.bar_chart(df.status.value_counts())
        st.subheader("Overdue complaints"); st.dataframe(overdue[["id", "text", "location", "priority", "department", "sla_due"]], use_container_width=True)
        st.download_button("⬇️ Export all complaints (CSV)", df.drop(columns=["contact"]).to_csv(index=False), "complaints.csv", "text/csv")

    elif page == "Map View":
        g = df[df.duplicate_of.isna() & df.lat.notna() & (df.status != "Resolved")]
        f = st.multiselect("Category", sorted(g.category.unique()))
        if f: g = g[g.category.isin(f)]
        if g.empty: st.info("No open complaints with coordinates yet. Add latitude/longitude when submitting.")
        else:
            st.map(g.assign(color=g.priority.map(COLOR), size=g.priority.map(SIZE)), latitude="lat", longitude="lon", color="color", size="size")
            st.caption("🔴 High  🟠 Medium  🟢 Low (open, unique complaints)")

    elif page == "Review Queue":
        q = df[(df.needs_review == 1) & (df.corrected == 0)]; st.write(f"{len(q)} complaints need review (low model confidence).")
        for _, r in q.head(10).iterrows():
            with st.expander(f"#{r.id}: {r.text[:70]}"):
                cat = st.selectbox("Correct category", list(DEPT), index=list(DEPT).index(r.category), key=f"c{r.id}")
                pri = st.selectbox("Correct priority", LEVELS, index=LEVELS.index(r.priority), key=f"p{r.id}")
                if st.button("Confirm", key=f"b{r.id}"):
                    con = db(); con.execute("UPDATE complaints SET category=?,priority=?,department=?,corrected=1,needs_review=0 WHERE id=?", (cat, pri, DEPT[cat], r.id))
                    con.commit(); con.close(); st.rerun()
        fixed = df[df.corrected == 1][["text", "category", "priority"]]
        st.divider(); st.write(f"{len(fixed)} human-corrected labels available for retraining.")
        if st.button("🔁 Retrain model with corrections", disabled=fixed.empty):
            with st.spinner("Training..."): train(extra=fixed)
            load_models.clear(); st.success("Model retrained and reloaded.")

    else:
        f1, f2, f3 = st.columns(3)
        cat = f1.multiselect("Category", sorted(df.category.dropna().unique())); pri = f2.multiselect("Priority", LEVELS)
        stt = f3.multiselect("Status", ["Open", "In Progress", "Resolved"])
        if cat: df = df[df.category.isin(cat)]
        if pri: df = df[df.priority.isin(pri)]
        if stt: df = df[df.status.isin(stt)]
        st.dataframe(df.drop(columns=["contact"], errors="ignore"), use_container_width=True)
        st.subheader("Update status (citizens are notified)")
        cid = st.number_input("Complaint ID", min_value=1, step=1); status = st.selectbox("New status", ["Open", "In Progress", "Resolved"])
        row = df[df.id == cid]
        if not row.empty and row.photo_path.iloc[0] and os.path.exists(row.photo_path.iloc[0]): st.image(row.photo_path.iloc[0], caption=f"Photo for #{cid}", width=300)
        if st.button("Update"):
            con = db(); con.execute("UPDATE complaints SET status=?, resolved_at=? WHERE id=? OR duplicate_of=?", (status, NOW() if status == "Resolved" else None, cid, cid))
            for i, ct in con.execute("SELECT id, contact FROM complaints WHERE id=? OR duplicate_of=?", (cid, cid)).fetchall():
                if ct: push(con, i, ct, f"Update: your complaint #{i} is now '{status}'.")
            con.commit(); con.close(); st.success("Updated, including linked duplicates.")
        with st.expander("Notification log"): st.dataframe(load_df("notifications"), use_container_width=True)
