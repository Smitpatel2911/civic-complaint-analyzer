"""Word + character TF-IDF -> Random Forest, for category and priority.
Supports English, Hinglish, typos, and retraining with admin-corrected labels."""
import os, random, joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

MODEL_FILE = os.path.join(os.environ.get("DATA_DIR", "."), "models.joblib")
random.seed(42)

BASE = {
    "Road Damage": ["big potholes on the road", "road is badly damaged and cracked", "broken uneven road surface",
                    "deep pit in the street", "damaged footpath and road edges", "sadak par bade gadde hain", "road toot gayi hai"],
    "Garbage": ["garbage not collected for days", "overflowing dustbin and waste on street", "trash piled up near the market",
                "no garbage pickup in our area", "foul smell from uncollected waste", "kachra nahi uthaya gaya", "gandagi aur kachre ka dher"],
    "Water Leakage": ["water pipe leaking on the road", "burst water main flooding the street", "continuous water leakage from pipeline",
                      "drinking water wasted from broken pipe", "tap line leakage near junction", "pani ki pipe leak ho rahi hai", "pipeline phat gayi hai pani beh raha hai"],
    "Streetlight": ["streetlight not working", "street lamp is broken and dark at night", "no lights on the lane since days",
                    "light pole bulb fused", "flickering street light", "streetlight band hai", "gali mein andhera hai light kharab"],
    "Drainage": ["drain is blocked and overflowing", "sewer line choked and dirty water on road", "waterlogging because drainage is clogged",
                 "open manhole without cover", "gutter overflowing near houses", "nala jam ho gaya hai", "naali ka ganda pani sadak par"],
}
MODS = {
    "High": ["causing accidents", "very dangerous for children", "urgent please help", "near the hospital and people are injured",
             "risk of electric shock", "emergency situation", "bahut khatarnak hai turant dekhiye", "accident ho rahe hain"],
    "Medium": ["for the last few days", "please fix soon", "affecting many residents", "since last week", "kai din se problem hai"],
    "Low": ["minor issue", "when you get time", "small problem only", "not urgent", "just reporting this", "chhoti si samasya"],
}
PRE = ["", "Please look into this:", "Complaint:", "Sir,", "Hello,", "Request:"]
LOC = ["near the bus stop", "in sector 5", "on main road", "in our colony", "near the school", "", "mandir ke paas"]

def typo(text):
    words = text.split()
    for i, w in enumerate(words):
        if len(w) > 4 and random.random() < 0.15:
            k = random.randrange(1, len(w) - 1); words[i] = w[:k] + w[k + 1:]
    return " ".join(words)

def generate_data(n=4000):
    rows = []
    for _ in range(n):
        cat = random.choice(list(BASE)); pri = random.choice(list(MODS))
        t = f"{random.choice(PRE)} {random.choice(BASE[cat])} {random.choice(LOC)} {random.choice(MODS[pri])}".strip()
        rows.append((typo(t) if random.random() < 0.3 else t, cat, pri))
    return pd.DataFrame(rows, columns=["text", "category", "priority"])

def make_pipe():
    feats = FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
                          ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))])
    return Pipeline([("features", feats), ("rf", RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1))])

def train(extra=None, evaluate=False, save=True):
    """extra: DataFrame(text, category, priority) of admin-corrected complaints (weighted x5)."""
    df = generate_data()
    if extra is not None and len(extra): df = pd.concat([df] + [extra] * 5, ignore_index=True)
    models = {}
    for target in ["category", "priority"]:
        if evaluate:
            Xtr, Xte, ytr, yte = train_test_split(df.text, df[target], test_size=0.2, random_state=42, stratify=df[target])
            print(f"\n=== {target} ===\n", classification_report(yte, make_pipe().fit(Xtr, ytr).predict(Xte)))
        models[target] = make_pipe().fit(df.text, df[target])
    if save: joblib.dump(models, MODEL_FILE)
    return models

if __name__ == "__main__":
    train(evaluate=True); print("Saved", MODEL_FILE)
