import requests as req
import cv2
import tempfile
import os
import threading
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

# ── passive alert (called by stream.py when person detected) ──

def send_alert(camera_index, camera_label, frame):
    """Sends photo alert to Telegram when AI detects a person."""
    try:
        timestamp = datetime.now().strftime("%d %b %Y at %H:%M:%S")
        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        cv2.imwrite(tmp.name, frame)
        tmp.close()

        caption = (
            f"🚨 *Person Detected*\n"
            f"📷 Camera: *{camera_label}* (CAM {camera_index + 1})\n"
            f"🕐 Time: {timestamp}"
        )

        with open(tmp.name, "rb") as photo:
            req.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "Markdown"},
                files={"photo": photo},
                timeout=10,
            )
        print(f"[TELEGRAM] ✅ Alert sent — {camera_label} at {timestamp}")
    except Exception as e:
        print(f"[TELEGRAM] ❌ Alert failed: {e}")
    finally:
        if os.path.exists(tmp.name):
            os.remove(tmp.name)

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

    loop.run_until_complete(app.run_polling())