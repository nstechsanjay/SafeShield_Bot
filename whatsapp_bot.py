import io
import json
import os
import re
import urllib.request
import httpx
import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from PIL import Image
from google import genai
from google.genai import types
from train_model import extract_url_features

load_dotenv(override=True)

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
WHATSAPP_TOKEN = os.environ["WHATSAPP_TOKEN"]
WHATSAPP_PHONE_ID = os.environ["WHATSAPP_PHONE_ID"]
WHATSAPP_VERIFY_TOKEN = os.environ["WHATSAPP_VERIFY_TOKEN"]

MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]
GREETINGS = {"hi", "hello", "hey", "hii", "namaste", "good morning", "good evening", "start"}
WELCOME_TEXT = (
    "👋 Hello! I'm your Family Scam Shield.\n\n"
    "Forward any suspicious SMS, WhatsApp message, link, or screenshot here, "
    "and I'll check if it's safe.\n\n"
    "Tip: Send 'lang Hindi' (or Kannada, Tamil, etc.) to change my reply language."
)

SYSTEM_PROMPT = """
You are a calm, protective digital-safety assistant helping families spot scams.

You will receive a forwarded message or screenshot, plus an ML URL risk score.
Use the ML score as one signal, but apply your own judgment (for example, official .gov.in or trusted domains are safe, whereas lookalike domains or shortened links asking for OTP/UPI/KYC are dangerous).
Respond ONLY with valid JSON matching this schema:
{
  "verdict": "HIGH RISK | SUSPICIOUS | LIKELY SAFE",
  "scam_type": "short label (e.g. Fake KYC, Parcel Scam, Legitimate Alert)",
  "reasons": ["2 to 3 simple, jargon-free points explaining why it is safe or risky"],
  "what_to_do": "one clear, calm next step"
}
Write all values (except the verdict label) in the user's requested language.
"""

client = genai.Client(api_key=GEMINI_API_KEY)
url_model = joblib.load("url_model.joblib")
user_languages: dict[str, str] = {}
app = FastAPI()


def extract_urls(text: str) -> list[str]:
    return re.findall(r"https?://\S+|www\.\S+", text or "")


def unshorten_url(url: str) -> str:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.geturl()
    except Exception:
        return url


def score_urls(urls: list[str]) -> list[dict]:
    if not urls:
        return []
    expanded = [unshorten_url(u) for u in urls]
    features_df = pd.DataFrame([extract_url_features(u) for u in expanded])
    probs = url_model.predict_proba(features_df)[:, 1]
    return [
        {"original_url": orig, "final_url": final, "ml_phishing_prob_pct": round(float(p) * 100, 1)}
        for orig, final, p in zip(urls, expanded, probs)
    ]


def format_reply(raw_json: str) -> str:
    data = json.loads(raw_json)
    emoji = {"HIGH RISK": "🚨", "SUSPICIOUS": "⚠️", "LIKELY SAFE": "✅"}.get(data.get("verdict", ""), "🔍")
    reasons = "\n".join(f"• {r}" for r in data.get("reasons", []))
    return (
        f"{emoji} *{data.get('verdict')}* — {data.get('scam_type')}\n\n"
        f"*Why:*\n{reasons}\n\n"
        f"*What to do:*\n{data.get('what_to_do')}"
    )


async def send_whatsapp_message(to_number: str, text: str):
    url = f"https://graph.facebook.com/v21.0/{WHATSAPP_PHONE_ID}/messages"
    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}", "Content-Type": "application/json"}
    payload = {"messaging_product": "whatsapp", "to": to_number, "type": "text", "text": {"body": text}}
    async with httpx.AsyncClient(timeout=10) as http:
        resp = await http.post(url, headers=headers, json=payload)
        print("Meta send status:", resp.status_code, resp.text)


async def download_whatsapp_image(media_id: str) -> Image.Image:
    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}"}
    async with httpx.AsyncClient(timeout=15) as http:
        meta = (await http.get(f"https://graph.facebook.com/v21.0/{media_id}", headers=headers)).json()
        img_resp = await http.get(meta["url"], headers=headers)
        return Image.open(io.BytesIO(img_resp.content))


@app.get("/webhook")
async def verify_webhook(
    hub_mode: str = Query(None, alias="hub.mode"),
    hub_verify_token: str = Query(None, alias="hub.verify_token"),
    hub_challenge: str = Query(None, alias="hub.challenge"),
):
    if hub_mode == "subscribe" and hub_verify_token == WHATSAPP_VERIFY_TOKEN:
        return int(hub_challenge) if hub_challenge.isdigit() else hub_challenge
    raise HTTPException(status_code=403, detail="Verification failed")


@app.post("/webhook")
async def receive_message(request: Request):
    body = await request.json()
    try:
        value = body["entry"][0]["changes"][0]["value"]
        if "messages" not in value:
            return {"status": "ignored"}  # Ignore delivery/read receipts

        msg = value["messages"][0]
        sender = msg["from"]
        msg_type = msg.get("type")

        text = ""
        contents = []

        if msg_type == "text":
            text = msg["text"]["body"]
        elif msg_type == "image":
            text = msg["image"].get("caption", "")
            contents.append(await download_whatsapp_image(msg["image"]["id"]))
        else:
            await send_whatsapp_message(sender, "Please send a text message, link, or screenshot.")
            return {"status": "ok"}

        clean = text.strip().lower().rstrip("!.")
        if clean.startswith("lang "):
            lang_choice = text.strip()[5:].strip()
            user_languages[sender] = lang_choice
            await send_whatsapp_message(sender, f"Language set to {lang_choice}.")
            return {"status": "ok"}

        if msg_type == "text" and not extract_urls(text) and clean in GREETINGS:
            await send_whatsapp_message(sender, WELCOME_TEXT)
            return {"status": "ok"}

        lang = user_languages.get(sender, "English")
        ml_results = score_urls(extract_urls(text))
        prompt = (
            f"Preferred reply language: {lang}\n"
            f"URL ML Model Assessment: {ml_results if ml_results else 'No URLs found'}\n"
            "<UNTRUSTED_USER_INPUT>\n"
            f"{text or '[See attached screenshot]'}\n"
            "</UNTRUSTED_USER_INPUT>"
        )
        contents.append(prompt)

        for model_id in MODELS:
            try:
                response = client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                    ),
                )
                await send_whatsapp_message(sender, format_reply(response.text))
                return {"status": "ok"}
            except Exception as e:
                print(f"Error on {model_id}: {e}")

        await send_whatsapp_message(sender, "All models are busy right now. Please try again in a moment.")
    except Exception as e:
        print("Webhook error:", e)

    return {"status": "ok"}
