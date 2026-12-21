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
MAX_HISTORY = 60

CATEGORIES = [
    "Economy & Markets",
    "Tech & AI",
    "Policy & Governance",
    "Science & Space",
    "Business & Startups",
    "Global Affairs",
    "Personal Finance & Tax",
    "Infrastructure & Energy",
]

MODEL_CANDIDATES = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


def load_history(path: str = HISTORY_FILE) -> list[str]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [str(x).strip() for x in data if str(x).strip()]
    except Exception as exc:
        print(f"Warning: could not read {path}: {exc}")
    return []


def save_history(path: str, headlines: list[str]) -> None:
    trimmed = headlines[-MAX_HISTORY:]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(trimmed, f, ensure_ascii=False, indent=2)
        f.write("\n")


def is_cibil_or_duplicate(headline: str, history: list[str]) -> bool:
    norm = " ".join(headline.lower().split())
    if "cibil" in norm:
        return True
    for old in history:
        old_norm = " ".join(old.lower().split())
        if norm == old_norm or (len(norm) > 18 and (norm in old_norm or old_norm in norm)):
            return True
    return False


def pick_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def generate_post_payload(history: list[str]) -> dict:
    client = genai.Client(api_key=GEMINI_API_KEY)
    chosen_category = random.choice(CATEGORIES)
    avoid_lines = "\n".join(f"- {h}" for h in history[-25:]) if history else "- None"

    system_rules = (
        "You are the editor for FirstShorts (https://firstshorts.in | @firstshorts). "
        "Return valid JSON only with keys: "
        "'headline' (max 10 words, punchy), "
        "'summary' (55 to 70 words, crisp factual English), and "
        "'caption' (engaging Instagram caption ending with: "
        "'Read 70-word updates in 5 languages at firstshorts.in (link in bio) ' "
        "plus 8 relevant hashtags)."
    )

    prompt = (
        f"Create 1 fresh, specific explainer post for Indian readers about: {chosen_category}.\n"
        "Strictly pick a NEW topic. Do NOT write about CIBIL scores or repeat any of these "
        f"already-posted headlines:\n{avoid_lines}"
    )

    last_err = None
    for model_name in MODEL_CANDIDATES:
        for attempt in range(2):
            try:
                print(f"Generating with {model_name} (attempt {attempt + 1})...")
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_rules,
                        response_mime_type="application/json",
                        temperature=0.9,
                    ),
                )
                raw = (resp.text or "").strip()
                raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                payload = json.loads(raw)
                headline = str(payload.get("headline", "")).strip()
                summary = str(payload.get("summary", "")).strip()
                caption = str(payload.get("caption", "")).strip()

                if not headline or not summary:
                    raise ValueError("Missing headline or summary in Gemini JSON response")
                if is_cibil_or_duplicate(headline, history):
                    raise ValueError(f"Duplicate or CIBIL headline rejected: {headline}")

                if not caption:
                    caption = (
                        f"{headline}\n\n{summary}\n\n"
                        "Read 70-word updates in 5 languages at firstshorts.in (link in bio) "
                        "#FirstShorts #IndiaNews #Explainer #DailyBrief #BusinessNews #TechNews #Finance #CurrentAffairs"
                    )

                return {
                    "category": chosen_category,
                    "headline": headline,
                    "summary": summary,
                    "caption": caption,
                }
            except Exception as exc:
                last_err = exc
                print(f"Attempt failed on {model_name}: {exc}")
                time.sleep(4 * (attempt + 1))

    raise RuntimeError(f"All Gemini models failed: {last_err}")


def render_card(category: str, headline: str, summary: str, out_path: str = "card.jpg") -> str:
    width, height = 1080, 1350
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Top brand accent bar (orange -> yellow -> red)
    draw.rectangle([0, 0, 360, 16], fill=(249, 115, 22))
    draw.rectangle([360, 0, 720, 16], fill=(250, 204, 21))
    draw.rectangle([720, 0, 1080, 16], fill=(239, 68, 68))

    # Folded "1" ribbon badge
    draw.rounded_rectangle([72, 72, 164, 164], radius=24, fill=(249, 115, 22))
    badge_font = pick_font(78, bold=True)
    draw.text((100, 76), "1", fill=(255, 255, 255), font=badge_font)

    brand_font = pick_font(38, bold=True)
    sub_font = pick_font(24, bold=False)
    draw.text((190, 82), "FirstShorts", fill=(255, 255, 255), font=brand_font)
    draw.text((190, 130), "firstshorts.in", fill=(148, 163, 184), font=sub_font)

    # Category pill
    cat_font = pick_font(26, bold=True)
    draw.rounded_rectangle([72, 220, 460, 276], radius=16, fill=(30, 41, 59))
    draw.text((96, 233), category.upper(), fill=(250, 204, 21), font=cat_font)

    # Headline
    headline_font = pick_font(58, bold=True)
    headline_lines = wrap_text(draw, headline, headline_font, width - 144)
    y = 330
    for line in headline_lines[:5]:
        draw.text((72, y), line, fill=(255, 255, 255), font=headline_font)
        y += 74

    # Divider
    y += 28
    draw.line([72, y, width - 72, y], fill=(51, 65, 85), width=3)
    y += 46

    # Summary
    summary_font = pick_font(38, bold=False)
    summary_lines = wrap_text(draw, summary, summary_font, width - 144)
    for line in summary_lines[:10]:
        draw.text((72, y), line, fill=(226, 232, 240), font=summary_font)
        y += 54

    # Footer
    draw.line([72, height - 140, width - 72, height - 140], fill=(51, 65, 85), width=2)
    footer_font = pick_font(28, bold=True)
    draw.text((72, height - 102), "@firstshorts  •  70-Word Daily Briefs", fill=(251, 146, 60), font=footer_font)

    img.save(out_path, format="JPEG", quality=92)
    return out_path


def upload_to_cloudinary(image_path: str) -> str:
    url = f"[https://api.cloudinary.com/v1_1/](https://api.cloudinary.com/v1_1/){CLOUDINARY_CLOUD}/image/upload"
    with open(image_path, "rb") as f:
        resp = requests.post(
            url,
            files={"file": f},
            data={"upload_preset": CLOUDINARY_PRESET},
            timeout=60,
        )
    resp.raise_for_status()
    data = resp.json()
    secure_url = data.get("secure_url")
    if not secure_url:
        raise RuntimeError(f"Cloudinary upload missing secure_url: {data}")
    return secure_url


def publish_to_instagram(image_url: str, caption: str) -> str:
    create_resp = requests.post(
        f"{GRAPH_BASE}/{IG_USER_ID}/media",
        headers=IG_HEADERS,
        data={
            "image_url": image_url,
            "caption": caption,
        },
        timeout=60,
    )
    create_resp.raise_for_status()
    creation_id = create_resp.json()["id"]

    # Brief wait for media container processing
    time.sleep(8)

    publish_resp = requests.post(
        f"{GRAPH_BASE}/{IG_USER_ID}/media_publish",
        headers=IG_HEADERS,
        data={"creation_id": creation_id},
        timeout=60,
    )
    publish_resp.raise_for_status()
    return publish_resp.json().get("id", creation_id)


def main() -> None:
    history = load_history(HISTORY_FILE)
    payload = generate_post_payload(history)
    print(f"Selected topic [{payload['category']}]: {payload['headline']}")

    card_path = render_card(payload["category"], payload["headline"], payload["summary"])
    image_url = upload_to_cloudinary(card_path)
    print(f"Uploaded card: {image_url}")

    media_id = publish_to_instagram(image_url, payload["caption"])
    print(f"Published to Instagram: {media_id}")

    history.append(payload["headline"])
    save_history(HISTORY_FILE, history)
    print(f"Saved headline to {HISTORY_FILE}")


if __name__ == "__main__":
    main()
