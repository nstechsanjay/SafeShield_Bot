import joblib
import pandas as pd
from train_model import extract_url_features

model = joblib.load("url_model.joblib")

test_urls = [
    # Legitimate URLs (simple + deep links with parameters)
    ("Safe - Root", "https://www.onlinesbi.sbi/"),
    ("Safe - Deep", "https://www.amazon.in/dp/B09G9BL5CP?ref=nav_logo"),
    ("Safe - Gov", "https://uidai.gov.in/en/my-aadhaar/update-aadhaar.html"),
    ("Safe - Docs", "https://docs.google.com/document/d/1AbCdEfGhIjK/edit"),

    # Realistic scam / phishing URLs
    ("Scam - Fake KYC", "http://sbi-kyc-update-verify.xyz/login.php?id=9921"),
    ("Scam - Courier", "https://indiapost-parcel-track.top/pay-customs"),
    ("Scam - IP Login", "http://192.168.1.45/secure-bank-login/verify"),
    ("Scam - Clean Hompage", "https://hdfc-rewards-claim.online"),
    ("Shortened Link", "https://bit.ly/3xYzClaimPrize"),
]

X_real = pd.DataFrame([extract_url_features(u) for _, u in test_urls])
probs = model.predict_proba(X_real)[:, 1]

print(f"{'Category':<22} | {'Phishing %':<10} | URL")
print("-" * 80)
for (label, url), p in zip(test_urls, probs):
    print(f"{label:<22} | {p * 100:>8.1f}%  | {url}")
