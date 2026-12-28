import threading
from stream import start_streams
from notifier import send_alert, offline_sender, start_bot

if __name__ == "__main__":
    # start telegram bot in background thread
    bot_thread = threading.Thread(target=start_bot, daemon=True)
    bot_thread.start()

    # sends a summary of alerts saved while the internet was off
    threading.Thread(target=offline_sender, daemon=True).start()

    # start camera streams with AI detection
    start_streams(
        labels=["Front Door", "Gate", "Backyard"],
        on_alert=send_alert
    )