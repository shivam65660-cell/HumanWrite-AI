from dotenv import load_dotenv
load_dotenv()

from humanwrite import create_app
import os

app = create_app()

if __name__ == "__main__":
    # Loopback only: the MVP is intended for the local computer, not public exposure.
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("DEBUG", "true").lower() == "true",
    )
