"""
Central configuration for the Message Notification Router.
All secrets are read from environment variables only (never hardcoded).
"""
import os
from pathlib import Path

# Load a .env file if present (copy .env.example -> .env and fill it in),
# so you don't have to re-export GEMINI_API_KEY every new terminal session.
# Safe no-op if python-dotenv isn't installed or no .env file exists.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# --- Paths -------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
MEDIA_DIR = DATASET_DIR / "media"
CACHE_DIR = CODE_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

MESSAGES_CSV = DATASET_DIR / "messages.csv"
SAMPLE_MESSAGES_CSV = DATASET_DIR / "sample_messages.csv"
USERS_CSV = DATASET_DIR / "users.csv"
GROUPS_CSV = DATASET_DIR / "groups.csv"
GROUP_MEMBERS_CSV = DATASET_DIR / "group_members.csv"
BUSINESS_ACCOUNTS_CSV = DATASET_DIR / "business_accounts.csv"
USER_BUSINESS_HISTORY_CSV = DATASET_DIR / "user_business_history.csv"
MESSAGE_HISTORY_CSV = DATASET_DIR / "message_history.csv"
MESSAGE_EVENTS_CSV = DATASET_DIR / "message_events.csv"
IMAGES_CSV = DATASET_DIR / "images.csv"
VOICE_NOTES_CSV = DATASET_DIR / "voice_notes.csv"
DAILY_NOTIFICATION_SUMMARY_CSV = DATASET_DIR / "daily_notification_summary.csv"

OUTPUT_CSV = DATASET_DIR / "output.csv"

# --- Model ---------------------------------------------------------------
# Read from env so the provider/model can be swapped without touching code.
# "gemini" uses Google's genuinely-free API tier (default). "anthropic" is
# also supported if you have Claude API credits.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").lower()

ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
# Stay comfortably under the free-tier RPM ceiling (varies 10-15 RPM by
# model/date) so we get clean 429-free runs instead of retry storms.
GEMINI_FREE_TIER_RPM = int(os.environ.get("GEMINI_FREE_TIER_RPM", "8"))

# Deterministic decoding: temperature 0 keeps repeated runs consistent,
# which the challenge asks for ("keep behavior deterministic where possible").
LLM_TEMPERATURE = 0
LLM_MAX_TOKENS = 1024

# How many historical messages to retrieve as candidate evidence per message.
RETRIEVAL_TOP_K = 6

# Local ASR model size for voice-note transcription (faster-whisper).
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "base")

ACTIONS = {"notify", "digest", "mute"}
MESSAGE_TYPES = {
    "personal", "urgent", "event", "payment", "business_update",
    "promotion", "greeting", "forward", "spam", "scam", "unknown",
}
