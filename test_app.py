# Quick test for the Fake News app. Run in the project folder:
#   python test_app.py
import json
import os
import joblib

print("=" * 40)
print("1. FILE CHECK")
print("=" * 40)
for f in ["app.py", "fake_news_model.joblib", "tfidf_vectorizer.joblib", "metrics.json"]:
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)

print("\n" + "=" * 40)
print("2. MODEL CHECK (no Streamlit)")
print("=" * 40)
model = joblib.load("fake_news_model.joblib")
vec = joblib.load("tfidf_vectorizer.joblib")
print("Model:", type(model).__name__)
print("Classes:", list(model.classes_), "(0 = REAL, 1 = FAKE)")

samples = {
    "formal news style": (
        "Senate committee approves infrastructure funding bill",
        "WASHINGTON - A Senate committee on Tuesday approved a funding bill that "
        "would allocate money for road and bridge repairs across several states, "
        "officials said. The measure passed after two days of hearings, during which "
        "lawmakers from both parties discussed how the money would be distributed. "
        "The bill now heads to the full Senate, where a vote is expected next month, "
        "according to a spokesman for the committee chairman.",
    ),
    "sensational style": (
        "UNBELIEVABLE!!! THEY ARE HIDING THE TRUTH FROM YOU [VIDEO]",
        "WAKE UP AMERICA! The mainstream media will NEVER show you this shocking "
        "video that exposes the elites and their secret plan. Share this before it "
        "gets DELETED! They do not want you to know what is really happening. "
        "Patriots everywhere are furious and demanding answers right now!!!",
    ),
}
names = {0: "REAL", 1: "FAKE"}
for name, (t, a) in samples.items():
    x = vec.transform([f"{t.strip()} {a.strip()}"])
    p = model.predict_proba(x)[0]
    pred = int(model.predict(x)[0])
    print(f"{name:20s} -> {names[pred]}  (REAL {p[0]*100:.1f}% | FAKE {p[1]*100:.1f}%)")

print("\n" + "=" * 40)
print("3. APP CHECK (runs app.py without opening a browser)")
print("=" * 40)
try:
    from streamlit.testing.v1 import AppTest
except Exception as e:
    print("Skipped: streamlit.testing not available:", e)
else:
    at = AppTest.from_file("app.py", default_timeout=60).run()
    print("App loads without error:", not at.exception)
    for i in range(2):
        at = AppTest.from_file("app.py", default_timeout=60).run()
        at.button[i].click().run()
        classify = [b for b in at.button if b.label == "Classify News"][0]
        classify.click().run()
        print(f"\nExample {i+1}: exceptions = {len(at.exception)}")
        for el in list(at.success) + list(at.error):
            print("  Result:", el.value)
        for el in at.warning:
            print("  Warning:", el.value)
    # empty input
    at = AppTest.from_file("app.py", default_timeout=60).run()
    classify = [b for b in at.button if b.label == "Classify News"][0]
    classify.click().run()
    print("\nEmpty input warning shown:", any("enter the news article" in w.value for w in at.warning))

print("\nDone. Copy this whole output and send it back.")
