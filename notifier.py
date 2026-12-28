import requests as req
import cv2
import json
import threading
import time
from pathlib import Path
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    ApplicationBuilder, CommandHandler, CallbackQueryHandler,
    MessageHandler, filters, ContextTypes, ConversationHandler
)
from config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, DVR_CHANNELS
from clipper import fetch_clip
from datetime import datetime, timedelta

# conversation states
PICK_DATE, PICK_CAMERA, PICK_TIME = range(3)

# ── passive alerts (called by stream.py when a person arrives) ──
# If the internet is down, alerts are saved to OFFLINE_DIR instead of being lost.
# Once Telegram is reachable again, each camera gets one summary with a few photos.

TELEGRAM_API  = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"
OFFLINE_DIR   = Path(__file__).parent / "offline_alerts"  # git-ignored
OFFLINE_RETRY = 30  # seconds between checks for whether the internet is back
FILE_TIME     = "%Y%m%d-%H%M%S-%f"

offline = threading.Event()  # set while Telegram can't be reached


class TelegramUnreachable(Exception):
    """No usable answer from Telegram, so it is worth trying again later."""


def _redact(error):
    # requests puts the full URL, which contains the bot token, in its error messages
    return str(error).replace(TELEGRAM_BOT_TOKEN, "***")


def _post(method, data, files=None, timeout=10):
    """Calls Telegram. Returns True if accepted, False if it rejected the request."""
    try:
        response = req.post(f"{TELEGRAM_API}/{method}", data=data, files=files, timeout=timeout)
    except req.RequestException as e:
        raise TelegramUnreachable(_redact(e)) from None
    if response.status_code == 429 or response.status_code >= 500:
        raise TelegramUnreachable(f"HTTP {response.status_code}")
    if not response.ok:
        print(f"[TELEGRAM] ❌ {method} rejected: {_redact(response.text[:200])}")
    return response.ok


def send_alert(camera_index, camera_label, frame):
    """Sends a photo alert to Telegram, or saves it for the summary if we're offline."""
    now       = datetime.now()
    timestamp = now.strftime("%d %b %Y at %H:%M:%S")
    ok, jpg   = cv2.imencode(".jpg", frame)
    if not ok:
        print(f"[TELEGRAM] ❌ Could not encode alert photo — {camera_label}")
        return
    jpg = jpg.tobytes()

    # while offline, save straight away: waiting for a timeout each time would fill the alert queue
    if not offline.is_set():
        caption = (
            f"🚨 *Person Detected*\n"
            f"📷 Camera: *{camera_label}* (CAM {camera_index + 1})\n"
            f"🕐 Time: {timestamp}"
        )
        try:
            if _post("sendPhoto",
                     {"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "Markdown"},
                     {"photo": ("alert.jpg", jpg)}):
                print(f"[TELEGRAM] ✅ Alert sent — {camera_label} at {timestamp}")
            return
        except TelegramUnreachable as e:
            offline.set()
            print(f"[TELEGRAM] ⚠ Can't reach Telegram, saving alerts until it's back: {e}")

    folder = OFFLINE_DIR / f"cam{camera_index + 1}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{now.strftime(FILE_TIME)}.jpg"
    part = path.with_suffix(".part")  # renamed when complete, so a half-written photo is never sent
    part.write_bytes(jpg)
    part.replace(path)
    print(f"[TELEGRAM] 💾 Alert saved — {camera_label} at {timestamp}")


def _send_summary(camera_label, photos):
    """Sends one camera's saved alerts as a summary: first, two from the middle, and last photo."""
    count = len(photos)
    times = [datetime.strptime(p.stem, FILE_TIME) for p in photos]
    picks = sorted({0, count // 3, 2 * count // 3, count - 1})
    text  = (
        f"📋 While the internet was off\n"
        f"📷 Camera: {camera_label}\n"
        f"🚶 About {count} {'person' if count == 1 else 'people'} detected\n"
        f"🕐 First: {times[0]:%d %b %H:%M:%S}\n"
        f"🕐 Last: {times[-1]:%d %b %H:%M:%S}\n"
        f"🖼 Photos from: {', '.join(f'{times[i]:%H:%M:%S}' for i in picks)}"
    )
    chat  = {"chat_id": TELEGRAM_CHAT_ID}
    files = {f"photo{i}": (f"{i}.jpg", photos[i].read_bytes()) for i in picks}
    if len(picks) == 1:  # Telegram albums need at least 2 photos
        sent = _post("sendPhoto", {**chat, "caption": text}, {"photo": files["photo0"]}, timeout=60)
    else:
        media = [{"type": "photo", "media": f"attach://{name}"} for name in files]
        media[0]["caption"] = text  # shown under the whole album
        sent = _post("sendMediaGroup", {**chat, "media": json.dumps(media)}, files, timeout=60)
    # if Telegram refuses the photos, still deliver the numbers
    return sent or _post("sendMessage", {**chat, "text": text})


def send_saved_alerts():
    """Sends a summary for every camera with saved alerts, deleting them once delivered."""
    if offline.is_set():
        _post("getMe", {})  # raises if Telegram is still unreachable
        offline.clear()     # from here on, new alerts go out live again
        print("[TELEGRAM] ✅ Telegram is reachable again")
    for folder in sorted(OFFLINE_DIR.glob("cam*")):
        photos = sorted(folder.glob("*.jpg"))
        if not photos:
            continue
        channel = int(folder.name[3:])
        label   = f"{DVR_CHANNELS.get(channel, 'Camera')} (CAM {channel})"
        if _send_summary(label, photos):
            for photo in photos:
                photo.unlink()
            print(f"[TELEGRAM] ✅ Summary sent — {label}, {len(photos)} alerts")


def offline_sender():
    """Runs in its own thread: delivers saved alerts once the internet is back."""
    while True:
        try:
            send_saved_alerts()
        except TelegramUnreachable:
            offline.set()
        except Exception as e:
            print(f"[TELEGRAM] ❌ Could not send saved alerts: {_redact(e)}")
        time.sleep(OFFLINE_RETRY)

# ── /fetch conversation handler ───────────────────────────────

async def fetch_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Step 1 — show date buttons."""
    today     = datetime.now()
    yesterday = today - timedelta(days=1)

    keyboard = [
        [
            InlineKeyboardButton(f"Today ({today.strftime('%d %b')})",     callback_data=f"date_{today.strftime('%d/%m/%Y')}"),
            InlineKeyboardButton(f"Yesterday ({yesterday.strftime('%d %b')})", callback_data=f"date_{yesterday.strftime('%d/%m/%Y')}"),
        ],
        [InlineKeyboardButton("📅 Pick a date (DD/MM/YYYY)", callback_data="date_custom")]
    ]
    await update.message.reply_text(
        "📅 *Which date do you want the recording from?*",
        reply_markup=InlineKeyboardMarkup(keyboard),
        parse_mode="Markdown"
    )
    return PICK_DATE

async def pick_date(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Step 2 — store date, show camera buttons."""
    query = update.callback_query
    await query.answer()

    if query.data == "date_custom":
        await query.edit_message_text("📅 Type the date in DD/MM/YYYY format:\nExample: 15/05/2026")
        return PICK_DATE

    date = query.data.replace("date_", "")
    context.user_data["date"] = date

    # build camera buttons from config
    keyboard = [[
        InlineKeyboardButton(f"CAM {ch} — {label}", callback_data=f"cam_{ch}")
    ] for ch, label in DVR_CHANNELS.items()]

    await query.edit_message_text(
        f"📷 *Which camera?*\nDate: {date}",
        reply_markup=InlineKeyboardMarkup(keyboard),
        parse_mode="Markdown"
    )
    return PICK_CAMERA

async def pick_date_custom(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handles manually typed date."""
    try:
        datetime.strptime(update.message.text.strip(), "%d/%m/%Y")
        context.user_data["date"] = update.message.text.strip()

        keyboard = [[
            InlineKeyboardButton(f"CAM {ch} — {label}", callback_data=f"cam_{ch}")
        ] for ch, label in DVR_CHANNELS.items()]

        await update.message.reply_text(
            f"📷 *Which camera?*\nDate: {update.message.text.strip()}",
            reply_markup=InlineKeyboardMarkup(keyboard),
            parse_mode="Markdown"
        )
        return PICK_CAMERA
    except ValueError:
        await update.message.reply_text("❌ Invalid format. Please type date as DD/MM/YYYY\nExample: 15/05/2026")
        return PICK_DATE

async def pick_camera(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Step 3 — store camera, ask for time."""
    query = update.callback_query
    await query.answer()

    channel = int(query.data.replace("cam_", ""))
    context.user_data["channel"] = channel
    context.user_data["label"]   = DVR_CHANNELS[channel]

    await query.edit_message_text(
        f"⏰ *What time?*\n"
        f"Date: {context.user_data['date']}\n"
        f"Camera: CAM {channel} — {DVR_CHANNELS[channel]}\n\n"
        f"Type time in 24hr format HH:MM\nExample: 14:30",
        parse_mode="Markdown"
    )
    return PICK_TIME

async def pick_time(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Step 4 — fetch and send the clip."""
    time_str = update.message.text.strip()

    try:
        datetime.strptime(time_str, "%H:%M")
    except ValueError:
        await update.message.reply_text("❌ Invalid time. Use HH:MM format\nExample: 14:30")
        return PICK_TIME

    date    = context.user_data["date"]
    channel = context.user_data["channel"]
    label   = context.user_data["label"]

    await update.message.reply_text(
        f"⏳ Fetching 15 min clip...\n"
        f"📷 CAM {channel} — {label}\n"
        f"📅 {date} at {time_str}\n\n"
        f"This may take a minute, please wait..."
    )

    # fetch clip in background so bot stays responsive
    def do_fetch():
        clip_path = fetch_clip(channel, date, time_str)
        if clip_path:
            with open(clip_path, "rb") as video:
                req.post(
                    f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendVideo",
                    data={
                        "chat_id": TELEGRAM_CHAT_ID,
                        "caption": f"📹 CAM {channel} — {label}\n📅 {date} at {time_str} (15 min clip)"
                    },
                    files={"video": video},
                    timeout=120,
                )
            print(f"[TELEGRAM] ✅ Clip sent for CH{channel}")
        else:
            req.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
                data={"chat_id": TELEGRAM_CHAT_ID, "text": "❌ Could not fetch clip. Check DVR connection or try a different time."},
                timeout=10,
            )

    threading.Thread(target=do_fetch, daemon=True).start()
    return ConversationHandler.END

async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("❌ Fetch cancelled.")
    return ConversationHandler.END

async def status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        f"✅ *Surveillance system is running*\n"
        f"📷 Cameras: {len(DVR_CHANNELS)} active\n"
        f"🕐 {datetime.now().strftime('%d %b %Y at %H:%M:%S')}",
        parse_mode="Markdown"
    )

# ── bot startup ───────────────────────────────────────────────

def start_bot():
    """Starts the Telegram bot in a background thread with its own event loop."""
    import asyncio

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    # Only answer the owner's chat. Without this, anyone who finds the bot could
    # trigger /fetch (DVR downloads) and /status. Messages from other chats are ignored.
    try:
        owner_only = filters.Chat(chat_id=int(TELEGRAM_CHAT_ID))
    except ValueError:
        raise RuntimeError("TELEGRAM_CHAT_ID in .env must be your numeric chat ID (e.g. 123456789).")

    fetch_handler = ConversationHandler(
        entry_points=[CommandHandler("fetch", fetch_start, filters=owner_only)],
        states={
            PICK_DATE:   [
                CallbackQueryHandler(pick_date, pattern="^date_"),
                MessageHandler(owner_only & filters.TEXT & ~filters.COMMAND, pick_date_custom)
            ],
            PICK_CAMERA: [CallbackQueryHandler(pick_camera, pattern="^cam_")],
            PICK_TIME:   [MessageHandler(owner_only & filters.TEXT & ~filters.COMMAND, pick_time)],
        },
        fallbacks=[CommandHandler("cancel", cancel, filters=owner_only)],
        per_message=False,
    )

    app.add_handler(fetch_handler)
    app.add_handler(CommandHandler("status", status, filters=owner_only))

    print("[BOT] ✅ Telegram bot started")
    print("[BOT] Commands: /fetch — get recording | /status — check system | /cancel — stop fetch")

    # bootstrap_retries=-1: if the internet is down at startup, keep trying instead of giving up
    # stop_signals=None: signal handlers only work in the main thread, and on Linux setting them here crashes
    loop.run_until_complete(app.run_polling(bootstrap_retries=-1, stop_signals=None))