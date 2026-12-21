import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
from google import genai
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]

MAX_RETRIES_PER_MODEL = 2
RETRY_SLEEP_SECONDS = 4
HISTORY_FILE = Path("posted_history.json")
MAX_HISTORY = 60
CARD_PATH = Path("card.jpg")

BOLD_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
REGULAR_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

CAPTION_CTA = "Read 70-word updates in 5 languages at firstshorts.in (link in bio)"
GRAPH_API_VERSION = "v27.0"
INSTAGRAM_PUBLISH_WAIT_SECONDS = 8

CARD_WIDTH = 1080
CARD_HEIGHT = 1350

POST_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "headline": {
            "type": "string",
            "description": "Punchy news headline, strictly maximum 10 words.",
        },
        "summary": {
            "type": "string",
            "description": "Crisp factual English news summary, strictly 55 to 70 words.",
        },
        "caption": {
            "type": "string",
            "description": (
                "Engaging Instagram caption ending with the exact CTA line followed by "
                "8 relevant hashtags."
            ),
        },
    },
    "required": ["headline", "summary", "caption"],
}


class PostPayload(BaseModel):
    headline: str = Field(min_length=3)
    summary: str = Field(min_length=20)
    caption: str = Field(min_length=20)


def get_required_env() -> dict[str, str]:
    keys = [
        "GEMINI_API_KEY",
        "IG_USER_ID",
        "IG_ACCESS_TOKEN",
        "CLOUDINARY_CLOUD",
        "CLOUDINARY_PRESET",
    ]
    env = {key: os.getenv(key, "").strip() for key in keys}
    missing = [key for key, value in env.items() if not value]
    if missing:
        raise EnvironmentError(f"Missing required environment variables: {', '.join(missing)}")
    return env


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", (text or "").strip()))


def contains_blocked_term(*texts: str) -> bool:
    return any("cibil" in (t or "").lower() for t in texts)


def load_history() -> list[str]:
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(item).strip() for item in data if str(item).strip()][-MAX_HISTORY:]
        if isinstance(data, dict) and isinstance(data.get("headlines"), list):
            return [
                str(item).strip() for item in data["headlines"] if str(item).strip()
            ][-MAX_HISTORY:]
    except Exception as exc:
        print(f"[history] Failed to read {HISTORY_FILE}: {exc}. Starting fresh.")
    return []


def save_history(history: list[str], new_headline: str) -> None:
    cleaned = [item.strip() for item in history if item.strip()]
    cleaned.append(new_headline.strip())
    deduped: list[str] = []
    seen: set[str] = set()
    for item in reversed(cleaned):
        key = normalize_text(item)
        if key and key not in seen:
            seen.add(key)
            deduped.append(item)
    deduped.reverse()
    HISTORY_FILE.write_text(
        json.dumps(deduped[-MAX_HISTORY:], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def extract_interaction_text(interaction: Any) -> str:
    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    chunks: list[str] = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) == "model_output":
            for block in getattr(step, "content", None) or []:
                if getattr(block, "type", None) == "text" and getattr(block, "text", None):
                    chunks.append(block.text)
    return "\n".join(chunks).strip()


def parse_post_payload(raw_text: str) -> PostPayload:
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            raise ValueError(f"Model output did not contain valid JSON: {cleaned[:300]}")
        parsed = json.loads(match.group(0))

    return PostPayload.model_validate(parsed)


def normalize_caption(caption: str) -> str:
    text = (caption or "").strip()
    hashtags = re.findall(r"#[A-Za-z0-9_]+", text)
    if CAPTION_CTA.lower() not in text.lower():
        body = re.sub(r"(?:#[A-Za-z0-9_]+\s*)+$", "", text).strip()
        if not hashtags:
            hashtags = [
                "#FirstShorts",
                "#IndiaNews",
                "#WorldNews",
                "#DailyBrief",
                "#BreakingNews",
                "#CurrentAffairs",
                "#NewsInBrief",
                "#FactsFirst",
            ]
        hashtags = hashtags[:8]
        while len(hashtags) < 8:
            defaults = [
                "#FirstShorts",
                "#IndiaNews",
                "#WorldNews",
                "#DailyBrief",
                "#NewsUpdate",
                "#CurrentAffairs",
                "#NewsInBrief",
                "#FactsFirst",
            ]
            for tag in defaults:
                if tag.lower() not in {h.lower() for h in hashtags}:
                    hashtags.append(tag)
                    break
        return f"{body}\n\n{CAPTION_CTA}\n\n{' '.join(hashtags)}"
    return text


def is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    retry_signals = (
        "503",
        "429",
        "unavailable",
        "resource_exhausted",
        "rate limit",
        "rate_limit",
        "overloaded",
        "temporarily",
        "timeout",
        "timed out",
    )
    return any(signal in msg for signal in retry_signals)


def is_not_found_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "404" in msg or "not_found" in msg or "not found" in msg


def build_prompts(history: list[str], rejected_headlines: list[str]) -> tuple[str, str]:
    ist_now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    today_label = ist_now.strftime("%B %d, %Y")
    avoid_list = (history + rejected_headlines)[-60:]
    avoid_block = "\n".join(f"- {h}" for h in avoid_list) if avoid_list else "- (none yet)"

    system_instruction = (
        "You are the senior desk editor for FirstShorts (firstshorts.in | @firstshorts), "
        "a crisp, factual, neutral India and World news briefing publication. "
        "Always write strictly verified, neutral third-person journalism with zero hype, "
        "zero clickbait, and zero fabricated statistics. "
        "NEVER cover or mention CIBIL, credit scores, or CIBIL-related topics."
    )

    user_prompt = f"""Generate one fresh, high-interest Instagram news brief for {today_label}.

Pick an important evergreen-accurate or major India/World news, economy, tech, space, trade, or policy development that does NOT duplicate any headline below.

Strictly avoid these already-posted or rejected headlines:
{avoid_block}

Return ONLY valid JSON with keys: "headline", "summary", "caption".
Rules:
1. "headline": Punchy, clear, maximum 10 words. Must NOT mention "CIBIL".
2. "summary": Crisp factual English, strictly between 55 and 70 words in neutral third-person tone (3 tight sentences, no bullet points, no emojis).
3. "caption": Engaging Instagram caption summarizing the takeaway, ending with the exact line:
{CAPTION_CTA}
followed on the next line by exactly 8 relevant hashtags.
4. Strictly NO mention of "CIBIL" anywhere in headline, summary, or caption."""

    return system_instruction, user_prompt


def generate_post_with_fallback(
    client: genai.Client,
    history: list[str],
) -> PostPayload:
    history_keys = {normalize_text(h) for h in history}
    rejected_headlines: list[str] = []
    last_error: Exception | None = None

    for topic_attempt in range(1, 4):
        system_instruction, user_prompt = build_prompts(history, rejected_headlines)

        for model_name in MODELS:
            for attempt in range(1, MAX_RETRIES_PER_MODEL + 1):
                try:
                    print(
                        f"[gemini] topic={topic_attempt}/3 model={model_name} "
                        f"attempt={attempt}/{MAX_RETRIES_PER_MODEL}"
                    )
                    interaction = client.interactions.create(
                        model=model_name,
                        input=user_prompt,
                        system_instruction=system_instruction,
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": POST_JSON_SCHEMA,
                        },
                        store=False,
                    )
                    raw_text = extract_interaction_text(interaction)
                    if not raw_text:
                        raise ValueError(f"Empty output_text returned by {model_name}")

                    payload = parse_post_payload(raw_text)
                    payload.headline = " ".join(payload.headline.split())
                    payload.summary = " ".join(payload.summary.split())
                    payload.caption = normalize_caption(payload.caption)

                    if contains_blocked_term(payload.headline, payload.summary, payload.caption):
                        rejected_headlines.append(payload.headline)
                        raise ValueError(f"Rejected blocked term (CIBIL) in: {payload.headline}")

                    hl_words = count_words(payload.headline)
                    if hl_words > 10:
                        rejected_headlines.append(payload.headline)
                        raise ValueError(f"Headline exceeds 10 words ({hl_words}): {payload.headline}")

                    sum_words = count_words(payload.summary)
                    if sum_words < 55 or sum_words > 70:
                        rejected_headlines.append(payload.headline)
                        raise ValueError(
                            f"Summary word count out of 55-70 range ({sum_words} words)"
                        )

                    if normalize_text(payload.headline) in history_keys:
                        rejected_headlines.append(payload.headline)
                        raise ValueError(f"Duplicate headline rejected: {payload.headline}")

                    print(
                        f"[gemini] Success with {model_name} "
                        f"(headline={hl_words}w, summary={sum_words}w)"
                    )
                    return payload

                except Exception as exc:
                    last_error = exc
                    print(
                        f"[gemini][error] model={model_name} "
                        f"attempt={attempt}/{MAX_RETRIES_PER_MODEL} failed: {exc}",
                        file=sys.stderr,
                    )

                    if isinstance(exc, ValueError) and any(
                        tag in str(exc)
                        for tag in ("CIBIL", "Duplicate headline", "exceeds 10 words", "55-70")
                    ):
                        break

                    if is_not_found_error(exc):
                        print(f"[gemini] 404 on {model_name}; moving to next model.")
                        break

                    if is_retryable_error(exc) and attempt < MAX_RETRIES_PER_MODEL:
                        print(
                            f"[gemini] Retryable error on {model_name}; "
                            f"sleeping {RETRY_SLEEP_SECONDS}s..."
                        )
                        time.sleep(RETRY_SLEEP_SECONDS)
                        continue

                    break

    raise RuntimeError(f"All Gemini models and retries failed. Last error: {last_error}")


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def render_card(payload: PostPayload, output_path: Path = CARD_PATH) -> Path:
    bg_color = (11, 18, 32)
    panel_color = (17, 28, 45)
    accent_color = (59, 130, 246)
    white = (248, 250, 252)
    muted = (148, 163, 184)
    body_color = (226, 232, 240)
    border_color = (38, 56, 84)

    img = Image.new("RGB", (CARD_WIDTH, CARD_HEIGHT), bg_color)
    draw = ImageDraw.Draw(img)

    # Subtle layered editorial frame
    draw.rectangle((0, 0, CARD_WIDTH, 14), fill=accent_color)
    draw.rounded_rectangle(
        (56, 72, CARD_WIDTH - 56, CARD_HEIGHT - 72),
        radius=36,
        fill=panel_color,
        outline=border_color,
        width=2,
    )

    margin_x = 112
    content_width = CARD_WIDTH - (margin_x * 2)

    ist_now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    date_label = ist_now.strftime("%d %b %Y").upper()

    badge_font = ImageFont.truetype(BOLD_FONT_PATH, 26)
    date_font = ImageFont.truetype(REGULAR_FONT_PATH, 24)
    footer_brand_font = ImageFont.truetype(BOLD_FONT_PATH, 30)
    footer_sub_font = ImageFont.truetype(REGULAR_FONT_PATH, 26)
    tagline_font = ImageFont.truetype(REGULAR_FONT_PATH, 24)

    # Top header badge + date
    brand_text = "FIRSTSHORTS"
    badge_bbox = draw.textbbox((0, 0), brand_text, font=badge_font)
    badge_w = (badge_bbox[2] - badge_bbox[0]) + 40
    badge_h = 52
    draw.rounded_rectangle(
        (margin_x, 128, margin_x + badge_w, 128 + badge_h),
        radius=12,
        fill=accent_color,
    )
    draw.text((margin_x + 20, 139), brand_text, font=badge_font, fill=white)

    date_bbox = draw.textbbox((0, 0), date_label, font=date_font)
    date_w = date_bbox[2] - date_bbox[0]
    draw.text(
        (CARD_WIDTH - margin_x - date_w, 140),
        date_label,
        font=date_font,
        fill=muted,
    )

    # Thin divider
    draw.rectangle((margin_x, 214, CARD_WIDTH - margin_x, 216), fill=border_color)

    # Dynamic headline sizing to fit cleanly without clipping
    y = 264
    headline_font = ImageFont.truetype(BOLD_FONT_PATH, 66)
    headline_lines: list[str] = []
    for size in (66, 60, 54, 48):
        headline_font = ImageFont.truetype(BOLD_FONT_PATH, size)
        headline_lines = wrap_text(draw, payload.headline, headline_font, content_width)
        if len(headline_lines) <= 4:
            break

    headline_line_h = int(headline_font.size * 1.24)
    for line in headline_lines:
        draw.text((margin_x, y), line, font=headline_font, fill=white)
        y += headline_line_h

    # Accent underline bar under headline
    y += 26
    draw.rounded_rectangle((margin_x, y, margin_x + 128, y + 8), radius=4, fill=accent_color)
    y += 48

    # Dynamic summary sizing to sit cleanly above footer
    max_summary_bottom = CARD_HEIGHT - 220
    summary_font = ImageFont.truetype(REGULAR_FONT_PATH, 38)
    summary_lines: list[str] = []
    for size in (38, 35, 32, 30):
        summary_font = ImageFont.truetype(REGULAR_FONT_PATH, size)
        summary_lines = wrap_text(draw, payload.summary, summary_font, content_width)
        total_h = len(summary_lines) * int(size * 1.48)
        if y + total_h <= max_summary_bottom:
            break

    summary_line_h = int(summary_font.size * 1.48)
    for line in summary_lines:
        draw.text((margin_x, y), line, font=summary_font, fill=body_color)
        y += summary_line_h

    # Footer bar
    footer_top = CARD_HEIGHT - 196
    draw.rectangle((margin_x, footer_top, CARD_WIDTH - margin_x, footer_top + 2), fill=border_color)

    draw.text((margin_x, footer_top + 28), "firstshorts.in  |  @firstshorts", font=footer_brand_font, fill=white)
    draw.text((margin_x, footer_top + 72), "Facts First. News in Brief.", font=tagline_font, fill=muted)

    pill_text = "NEWS BRIEF"
    pill_bbox = draw.textbbox((0, 0), pill_text, font=footer_sub_font)
    pill_w = (pill_bbox[2] - pill_bbox[0]) + 34
    draw.rounded_rectangle(
        (CARD_WIDTH - margin_x - pill_w, footer_top + 36, CARD_WIDTH - margin_x, footer_top + 86),
        radius=10,
        outline=accent_color,
        width=2,
    )
    draw.text(
        (CARD_WIDTH - margin_x - pill_w + 17, footer_top + 46),
        pill_text,
        font=footer_sub_font,
        fill=accent_color,
    )

    img.save(output_path, format="JPEG", quality=92, optimize=True)
    print(f"[card] Saved {output_path} ({output_path.stat().st_size} bytes)")
    return output_path


def upload_to_cloudinary(image_path: Path, cloud_name: str, upload_preset: str) -> str:
    url = f"https://api.cloudinary.com/v1_1/{cloud_name}/image/upload"
    with image_path.open("rb") as f:
        response = requests.post(
            url,
            data={"upload_preset": upload_preset},
            files={"file": (image_path.name, f, "image/jpeg")},
            timeout=60,
        )
    if not response.ok:
        raise RuntimeError(f"Cloudinary upload failed ({response.status_code}): {response.text}")
    secure_url = response.json().get("secure_url")
    if not secure_url:
        raise RuntimeError(f"Cloudinary response missing secure_url: {response.text}")
    print(f"[cloudinary] Uploaded image: {secure_url}")
    return str(secure_url)


def publish_to_instagram(
    ig_user_id: str,
    access_token: str,
    image_url: str,
    caption: str,
) -> str:
    base = f"https://graph.facebook.com/{GRAPH_API_VERSION}/{ig_user_id}"

    create_resp = requests.post(
        f"{base}/media",
        data={
            "image_url": image_url,
            "caption": caption,
            "access_token": access_token,
        },
        timeout=60,
    )
    if not create_resp.ok:
        raise RuntimeError(
            f"Instagram /media creation failed ({create_resp.status_code}): {create_resp.text}"
        )
    creation_id = create_resp.json().get("id")
    if not creation_id:
        raise RuntimeError(f"Instagram /media response missing id: {create_resp.text}")
    print(f"[instagram] Media container created: {creation_id}")

    print(f"[instagram] Waiting {INSTAGRAM_PUBLISH_WAIT_SECONDS}s before publish...")
    time.sleep(INSTAGRAM_PUBLISH_WAIT_SECONDS)

    publish_resp = requests.post(
        f"{base}/media_publish",
        data={
            "creation_id": creation_id,
            "access_token": access_token,
        },
        timeout=60,
    )
    if not publish_resp.ok:
        raise RuntimeError(
            f"Instagram /media_publish failed ({publish_resp.status_code}): {publish_resp.text}"
        )
    post_id = publish_resp.json().get("id", "")
    print(f"[instagram] Published successfully! Post ID: {post_id}")
    return str(post_id)


def main() -> int:
    env = get_required_env()
    history = load_history()

    client = genai.Client(api_key=env["GEMINI_API_KEY"])
    payload = generate_post_with_fallback(client, history)

    render_card(payload, CARD_PATH)
    image_url = upload_to_cloudinary(
        CARD_PATH,
        env["CLOUDINARY_CLOUD"],
        env["CLOUDINARY_PRESET"],
    )
    publish_to_instagram(
        env["IG_USER_ID"],
        env["IG_ACCESS_TOKEN"],
        image_url,
        payload.caption,
    )
    save_history(history, payload.headline)
    print(f"[done] Posted and saved to {HISTORY_FILE}: {payload.headline}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[fatal] {exc}", file=sys.stderr)
        raise SystemExit(1)
