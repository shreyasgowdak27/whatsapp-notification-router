"""
Loads every dataset/*.csv file and joins them into a single per-message
"context" object that carries everything the router needs to reason about
one incoming message: the message itself, the receiving user's behavior,
the group or business context, and the sender's history with that user.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import config


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _index_by(rows: list[dict], key: str) -> dict[str, dict]:
    return {r[key]: r for r in rows if r.get(key)}


def _index_multi(rows: list[dict], key: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        k = r.get(key)
        if k:
            out.setdefault(k, []).append(r)
    return out


@dataclass
class Dataset:
    messages: list[dict]
    sample_messages: list[dict]
    users_by_id: dict[str, dict]
    groups_by_id: dict[str, dict]
    group_members: dict[str, list[dict]]  # group_id -> list of member rows
    group_member_by_pair: dict[tuple[str, str], dict]  # (group_id,user_id) -> row
    businesses_by_id: dict[str, dict]
    user_business_history: dict[tuple[str, str], dict]  # (user_id,business_id) -> row
    message_history: list[dict]
    message_history_by_id: dict[str, dict]
    message_events_by_msg_id: dict[str, dict]
    images_by_id: dict[str, dict]
    voice_notes_by_id: dict[str, dict]
    daily_summary_by_user: dict[str, list[dict]]


def load_dataset() -> Dataset:
    messages = _read_csv(config.MESSAGES_CSV)
    sample_messages = _read_csv(config.SAMPLE_MESSAGES_CSV)
    users = _read_csv(config.USERS_CSV)
    groups = _read_csv(config.GROUPS_CSV)
    group_members = _read_csv(config.GROUP_MEMBERS_CSV)
    businesses = _read_csv(config.BUSINESS_ACCOUNTS_CSV)
    ubh = _read_csv(config.USER_BUSINESS_HISTORY_CSV)
    message_history = _read_csv(config.MESSAGE_HISTORY_CSV)
    message_events = _read_csv(config.MESSAGE_EVENTS_CSV)
    images = _read_csv(config.IMAGES_CSV)
    voice_notes = _read_csv(config.VOICE_NOTES_CSV)
    daily_summary = _read_csv(config.DAILY_NOTIFICATION_SUMMARY_CSV)

    group_member_by_pair = {
        (r["group_id"], r["user_id"]): r for r in group_members
    }
    ubh_by_pair = {(r["user_id"], r["business_id"]): r for r in ubh}
    message_events_by_msg = {r["message_id"]: r for r in message_events}

    return Dataset(
        messages=messages,
        sample_messages=sample_messages,
        users_by_id=_index_by(users, "user_id"),
        groups_by_id=_index_by(groups, "group_id"),
        group_members=_index_multi(group_members, "group_id"),
        group_member_by_pair=group_member_by_pair,
        businesses_by_id=_index_by(businesses, "business_id"),
        user_business_history=ubh_by_pair,
        message_history=message_history,
        message_history_by_id=_index_by(message_history, "message_id"),
        message_events_by_msg_id=message_events_by_msg,
        images_by_id=_index_by(images, "image_id"),
        voice_notes_by_id=_index_by(voice_notes, "voice_note_id"),
        daily_summary_by_user=_index_multi(daily_summary, "user_id"),
    )


@dataclass
class MessageContext:
    """Everything relevant to route a single incoming message."""
    message: dict
    user: Optional[dict]
    group: Optional[dict]
    group_membership: Optional[dict]  # this user's row in group_members for this group
    business: Optional[dict]
    user_business_history: Optional[dict]
    sender_user: Optional[dict]
    image_path: Optional[str] = None
    voice_note_path: Optional[str] = None
    recent_daily_summary: list[dict] = field(default_factory=list)


def build_context(msg: dict, ds: Dataset) -> MessageContext:
    user = ds.users_by_id.get(msg["user_id"])
    group = ds.groups_by_id.get(msg["group_id"]) if msg.get("group_id") else None
    group_membership = None
    if msg.get("group_id"):
        group_membership = ds.group_member_by_pair.get((msg["group_id"], msg["user_id"]))
    business = ds.businesses_by_id.get(msg["business_id"]) if msg.get("business_id") else None
    ubh = None
    if msg.get("business_id"):
        ubh = ds.user_business_history.get((msg["user_id"], msg["business_id"]))
    sender_user = ds.users_by_id.get(msg["sender_user_id"]) if msg.get("sender_user_id") else None

    image_path = None
    voice_note_path = None
    if msg.get("media_type") == "image" and msg.get("media_id"):
        row = ds.images_by_id.get(msg["media_id"])
        if row:
            image_path = str(config.REPO_ROOT / "dataset" / row["file_path"])
    elif msg.get("media_type") == "voice" and msg.get("media_id"):
        row = ds.voice_notes_by_id.get(msg["media_id"])
        if row:
            voice_note_path = str(config.REPO_ROOT / "dataset" / row["file_path"])

    recent_daily = ds.daily_summary_by_user.get(msg["user_id"], [])[-7:]

    return MessageContext(
        message=msg,
        user=user,
        group=group,
        group_membership=group_membership,
        business=business,
        user_business_history=ubh,
        sender_user=sender_user,
        image_path=image_path,
        voice_note_path=voice_note_path,
        recent_daily_summary=recent_daily,
    )
