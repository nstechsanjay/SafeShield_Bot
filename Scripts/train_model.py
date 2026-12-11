
import re
from urllib.parse import urlparse
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

CSV_PATH = "PhiUSIIL_Phishing_URL_Dataset.csv"
SUSPICIOUS_TLDS = {"xyz", "top", "club", "online", "site", "info", "click", "tk", "ml", "ga"}


def extract_url_features(url: str) -> dict:
    url = str(url).strip()
    parsed = urlparse(url if "://" in url else f"http://{url}")
    host = (parsed.hostname or "").lower().removeprefix("www.")
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    parts = [p for p in host.split(".") if p]

    return {
        "host_len": len(host),
        "num_dots": host.count("."),
        "num_hyphens": host.count("-"),
        "num_digits": sum(c.isdigit() for c in host),
        "num_subdomains": max(0, len(parts) - 2),
        "has_at_symbol": int("@" in url),
        "has_ip": int(bool(re.match(r"^\d{1,3}(\.\d{1,3}){3}$", host))),
        "is_https": int(parsed.scheme.lower() == "https"),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "has_login_kw": int(any(k in url.lower() for k in ("login", "verify", "kyc", "update", "secure", "bank"))),
    }


if __name__ == "__main__":
    df = pd.read_csv(CSV_PATH)
    url_col = "URL" if "URL" in df.columns else "url"
    label_col = "label" if "label" in df.columns else "Label"

    print("Sample rows (verify whether 1 = phishing or 1 = legitimate):")
    print(df[[url_col, label_col]].head(5))
    print("\nLabel counts:\n", df[label_col].value_counts())

    # In PhiUSIIL: 0 = phishing, 1 = legitimate
    PHISHING_LABEL = 0
    y = (df[label_col] == PHISHING_LABEL).astype(int)

    # Deduplicate URLs before splitting to prevent leakage
    df_clean = pd.DataFrame({"url": df[url_col], "target": y}).drop_duplicates(subset=["url"])
    X = pd.DataFrame([extract_url_features(u) for u in df_clean["url"]])
    y_clean = df_clean["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_clean, test_size=0.2, random_state=42, stratify=y_clean
    )

    model = HistGradientBoostingClassifier(max_iter=200, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("\nClassification Report (1 = Phishing, 0 = Safe):")
    print(classification_report(y_test, preds, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

    joblib.dump(model, "url_model.joblib")
    print("Saved url_model.joblib")

