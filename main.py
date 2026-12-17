import threading
from stream import start_streams
from notifier import send_alert, start_bot

if __name__ == "__main__":
    # start telegram bot in background thread
    bot_thread = threading.Thread(target=start_bot, daemon=True)
    bot_thread.start()

    # start camera streams with AI detection
    start_streams(
        labels=["Front Door", "Gate", "Backyard"],
        on_alert=send_alert
    )