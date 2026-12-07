# SafeShield_Bot
SafeShield_Bot is a Telegram and Whatsapp bot Which Helps to Detect Phishing/Suspicious Links and Images.
User Can Send/Forward Suspicious Links/Screenshots.
## How It Works

When a user forwards a message or screenshot, the bot runs three steps:

1. Casual greetings (`hi`, `hello`) and language commands (`/lang Hindi`) are handled directly without calling any API.
2. Local URL Check (`url_model.joblib`)* Any links in the message are extracted and scored by a local `scikit-learn` (`HistGradientBoostingClassifier`) model using only the URL text (length, domain structure, HTTPS, suspicious TLDs, keywords). The server never opens or downloads suspicious webpages.
3. Final Check (Gemini API):The message, screenshot (if attached), and the local URL score are sent to Gemini, which returns a clear verdict (`HIGH RISK`, `SUSPICIOUS`, or `LIKELY SAFE`), short reasons, and what to do next in the user's chosen language.

## Model Accuracy

The URL model was trained on the [UCI PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) (235,795 URLs, deduplicated before an 80/20 split, tested on 47,074 URLs) using URL-text features only:

- *Accuracy: 94.10%
- *Phishing Precision: 96.88%
- *Phishing Recall: 89.05%

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. *Add your API keys:*
   Add Your Keys in .env File
   
   GEMINI_API_KEY=
   TELEGRAM_TOKEN=
   WHATSAPP_TOKEN=
   WHATSAPP_PHONE_ID=
   WHATSAPP_VERIFY_TOKEN=
   ```

4. **Run the Telegram bot:**
   ```bash
   python bot.py
   ```

5. **Run the WhatsApp bot:**
   ```bash
   python -m uvicorn whatsapp_bot:app --app-dir scripts --port 8000
   Use 2nd Terminal to run Simultaneously(Both Uvicorn and Cloudflare)
   cloudflared tunnel --url http://localhost:8000
   ```
   Paste `https://<your-tunnel-url>/webhook` and your `WHATSAPP_VERIFY_TOKEN` into the Meta Developer Dashboard under **WhatsApp > Configuration > Webhook**, then subscribe to `messages`.

## Re-training the Model (Optional)

A pre-trained `url_model.joblib` is already included. If you want to re-train it yourself, download `PhiUSIIL_Phishing_URL_Dataset.csv` into the project root and run:

```bash
python scripts/train_url_model.py
```


Any Doubt Feel Free to Drop a Message or Mail
nstechsanjay@proton.me
