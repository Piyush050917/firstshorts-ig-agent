import json
import os
import random
import time
import requests
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
IG_USER_ID = os.environ["IG_USER_ID"]
IG_ACCESS_TOKEN = os.environ["IG_ACCESS_TOKEN"]
CLOUDINARY_CLOUD = os.environ["CLOUDINARY_CLOUD"]
CLOUDINARY_PRESET = os.environ["CLOUDINARY_PRESET"]
GRAPH_BASE = "https://graph.facebook.com/v27.0"
IG_HEADERS = {"Authorization": f"Bearer {IG_ACCESS_TOKEN}"}
HISTORY_FILE = "posted_history.json"

# 1. Load previously posted headlines so topics never repeat
if os.path.exists(HISTORY_FILE):
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            posted_history = json.load(f)
    except json.JSONDecodeError:
        posted_history = []
else:
    posted_history = []

# Rotate across fresh categories each run
CATEGORIES = [
    "Artificial Intelligence & Future Tech",
    "Indian Stock Market & Personal Finance Basics",
    "Cybersecurity & Online Scam Protection",
    "Space, Science & Green Energy",
    "EVs, Automobiles & Smart Mobility",
    "World Geopolitics & Global Trade",
    "Digital Payments, UPI & Fintech in India",
    "Productivity, Career & Learning Tools",
]
chosen_category = random.choice(CATEGORIES)
avoid_list = "\n- ".join(posted_history[-40:]) if posted_history else "None yet"

# 2. Draft a fresh FirstShorts card + caption using Gemini 3.8 Flash
client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(api_version="v1beta"),
)
system_rules = (
    "You are the editor for FirstShorts (https://firstshorts.in | @firstshorts). "
    "Return valid JSON only with keys: "
    "'headline' (max 10 words, punchy), "
    "'summary' (55 to 70 words, crisp factual English), and "
    "'caption' (engaging Instagram caption ending with: "
    "'Read 70-word updates in 5 languages at firstshorts.in (link in bio) 📲' "
    "plus 8 relevant hashtags)."
)
prompt = (
    f"Create 1 fresh, specific explainer post for Indian readers about: {chosen_category}.\n"
    "Strictly pick a NEW topic. Do NOT write about CIBIL scores or repeat any of these "
    "already-posted headlines:\n"
    f"- {avoid_list}"
)

MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
resp = None
last_err = None
for model_name in MODELS:
    for attempt in range(2):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_rules,
                    response_mime_type="application/json",
                    temperature=0.9,
                ),
            )
            break
        except Exception as e:
            last_err = e
            time.sleep(5 * (attempt + 1))
    if resp is not None:
        break
if resp is None:
    raise last_err
raw = resp.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
post = json.loads(raw)

# 3. Render a 1080x1350 (4:5) JPEG card
img = Image.new("RGB", (1080, 1350), color=(15, 23, 42))
draw = ImageDraw.Draw(img)
try:
    f_brand = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 38
    )
    f_head = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 62
    )
    f_body = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 40
    )
except OSError:
    f_brand = f_head = f_body = ImageFont.load_default()

draw.rectangle([(80, 90), (104, 142)], fill=(239, 68, 68))
draw.text((124, 96), "FIRSTSHORTS DAILY", font=f_brand, fill=(255, 255, 255))


def draw_wrapped(text, font, color, x, y, max_px, line_h):
    words, line = text.split(), ""
    for word in words:
        test = f"{line} {word}".strip()
        if draw.textlength(test, font=font) > max_px and line:
            draw.text((x, y), line, font=font, fill=color)
            y += line_h
            line = word
        else:
            line = test
    if line:
        draw.text((x, y), line, font=font, fill=color)
        y += line_h
    return y


next_y = draw_wrapped(post["headline"], f_head, (250, 204, 21), 80, 270, 920, 80)
draw_wrapped(post["summary"], f_body, (226, 232, 240), 80, next_y + 56, 920, 58)
draw.text(
    (80, 1210),
    "firstshorts.in  |  @firstshorts",
    font=f_brand,
    fill=(148, 163, 184),
)
img.save("card.jpg", "JPEG", quality=92)

# 4. Upload JPEG to Cloudinary to get a public .jpg URL
with open("card.jpg", "rb") as f:
    up = requests.post(
        f"[https://api.cloudinary.com/v1_1/](https://api.cloudinary.com/v1_1/){CLOUDINARY_CLOUD}/image/upload",
        data={"upload_preset": CLOUDINARY_PRESET},
        files={"file": f},
        timeout=30,
    )
up.raise_for_status()
image_url = up.json()["secure_url"].rsplit(".", 1)[0] + ".jpg"

# 5. Create Instagram media container
c_resp = requests.post(
    f"{GRAPH_BASE}/{IG_USER_ID}/media",
    headers=IG_HEADERS,
    data={"image_url": image_url, "caption": post["caption"]},
    timeout=30,
)
c_resp.raise_for_status()
creation_id = c_resp.json()["id"]

# 6. Wait until Meta finishes processing the container
status = None
for _ in range(6):
    time.sleep(5)
    s_resp = requests.get(
        f"{GRAPH_BASE}/{creation_id}",
        headers=IG_HEADERS,
        params={"fields": "status_code,status"},
        timeout=30,
    )
    s_resp.raise_for_status()
    status = s_resp.json().get("status_code")
    if status in ("FINISHED", "PUBLISHED", "ERROR", "EXPIRED"):
        break

if status == "PUBLISHED":
    print("Container already published:", creation_id)
    raise SystemExit(0)
if status != "FINISHED":
    raise RuntimeError(f"Container not ready (status={status})")

# 7. Publish to @firstshorts
p_resp = requests.post(
    f"{GRAPH_BASE}/{IG_USER_ID}/media_publish",
    headers=IG_HEADERS,
    data={"creation_id": creation_id},
    timeout=30,
)
p_resp.raise_for_status()
print("Published Instagram Media ID:", p_resp.json().get("id"))
print("Headline posted:", post["headline"])

# 8. Save headline to posted_history.json so it won't be repeated
posted_history.append(post["headline"])
with open(HISTORY_FILE, "w", encoding="utf-8") as f:
    json.dump(posted_history, f, indent=2, ensure_ascii=False)
