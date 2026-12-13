import os
import sys
import re
import json
import hashlib
import datetime as dt
from zoneinfo import ZoneInfo

import requests
from telethon.sync import TelegramClient
from telethon.sessions import StringSession
from telethon.errors import FloodWaitError, AuthKeyDuplicatedError

TZ = ZoneInfo("Asia/Colombo")
CLASSES_FILE = "classes.json"
STATE_FILE = "state.json"
HEARTBEAT_FILE = "heartbeat.txt"
KEEP_DAYS = 7
FIRST_RUN_LOOKBACK_DAYS = 3
MAX_MESSAGES_PER_GROUP = 40
CHUNK_SIZE = 20
SUBJECTS = {"Physics", "Chemistry", "Combined Maths", "Other"}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")

SYSTEM_PROMPT = """You read messages from Sri Lankan A/L tuition class groups (Sinhala, English or mixed) and keep a class schedule up to date.

A CLASS is a live session, lecture, revision session or test at a specific date and time. Ignore everything else: advertising, results, fees, links, greetings, homework, recordings, lesson lists and general chat.

Input JSON: now (Asia/Colombo), existing_classes (id, subject, topic, date, start, status), messages (i, subject_hint, sent_at in Asia/Colombo, text).

Reply with ONLY JSON: {"actions": [...]}. Each action is one of:
{"action":"add","msg":<i>,"subject":"Physics|Chemistry|Combined Maths|Other","topic":"...","topic_en":"...","date":"YYYY-MM-DD","start":"HH:MM","end":"HH:MM or null","mode":"..."}
{"action":"update","msg":<i>,"id":"<existing class id>", plus only the fields that changed}
{"action":"cancel","msg":<i>,"id":"<existing class id>"}
Messages that are not about a class get no action.

Rules:
1. Resolve dates from the message's sent_at, not from now. Sinhala: අද = today, හෙට = tomorrow, අනිද්දා = the day after tomorrow, ඉරිදා = Sunday, සඳුදා = Monday, අඟහරුවාදා = Tuesday, බදාදා = Wednesday, බ්‍රහස්පතින්දා = Thursday, සිකුරාදා = Friday, සෙනසුරාදා = Saturday. Month names may be Sinhala or English. If only a month and day are given, use the year of sent_at. Numbers like 2026 or 2027 in a title usually mean the exam batch year, not the date of the class.
2. Times are 24-hour HH:MM. Sinhala: උදේ = morning, දහවල් = midday, හවස = evening (PM), රෑ = night (PM, so රෑ 7.00 is 19:00). 7.00 and 7:00 mean the same. A trailing ට means at. If AM or PM is unclear, pick the most likely for a tuition class.
3. subject: use subject_hint when it is given. Otherwise infer it from the topic (for example thermal physics is Physics, organic chemistry is Chemistry, pure or applied maths is Combined Maths), else Other.
4. topic: the lesson or unit name in the original language, short (under 60 characters), and topic_en: its English translation. Use null if the message gives no topic.
5. mode: a short label such as Zoom, YouTube, Zoom + YouTube, Physical, or null.
6. NEVER output URLs, meeting IDs, passcodes, phone numbers or group names, in any field.
7. If a message repeats a class that is already in existing_classes (same subject, date and start), output nothing. If it changes the date, time, topic or mode of an existing class (for example moved, postponed, now at 5 PM), output update with that class's id. If it cancels one, output cancel with that id.
8. A message listing several classes (a timetable) produces one add per class, only for dates within the next 14 days.
9. Be conservative. If the date or the time cannot be worked out, output nothing for that message. Never guess.
"""


def env(name):
    v = os.environ.get(name, "").strip()
    if not v:
        print(f"Missing secret: {name}")
        sys.exit(1)
    return v


def load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def parse_groups(raw):
    out = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        title, _, subject = line.partition("::")
        subject = subject.strip()
        out.append((title.strip().casefold(), subject if subject in SUBJECTS else None))
    return out


def find_targets(client, wanted):
    targets = []
    for d in client.iter_dialogs():
        if not (d.is_group or d.is_channel):
            continue
        name = (d.name or "").casefold()
        for needle, subject in wanted:
            if needle and needle in name:
                targets.append((d.entity, d.id, subject))
                break
    return targets


def fetch_new(client, entity, last_id, now):
    got = []
    cutoff = now - dt.timedelta(days=FIRST_RUN_LOOKBACK_DAYS)
    kwargs = {"limit": MAX_MESSAGES_PER_GROUP}
    if last_id:
        kwargs["min_id"] = last_id
    for m in client.iter_messages(entity, **kwargs):
        if not last_id and m.date.astimezone(TZ) < cutoff:
            break
        got.append(m)
    max_id = max([m.id for m in got], default=last_id)
    texts = [m for m in got if m.message and len(m.message.strip()) >= 12]
    texts.reverse()
    return max_id, texts


def clean(s, limit=60):
    if s is None:
        return None
    s = re.sub(r"https?://\S+|www\.\S+", "", str(s))
    s = re.sub(r"\+?\d[\d\s-]{8,}\d", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:limit] or None


def valid_date(v):
    if not (isinstance(v, str) and DATE_RE.match(v)):
        return False
    try:
        dt.date.fromisoformat(v)
        return True
    except ValueError:
        return False


def valid_time(v):
    return isinstance(v, str) and TIME_RE.match(v) is not None


def make_id(salt, date, start):
    return hashlib.sha1(f"{salt}|{date}|{start}".encode()).hexdigest()[:8]


def call_gemini(key, model, payload):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": json.dumps(payload, ensure_ascii=False)}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    r = requests.post(
        url,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json=body,
        timeout=120,
    )
    if r.status_code in (429, 500, 503):
        return None
    if r.status_code >= 400:
        print(f"Gemini error {r.status_code}")
        r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    data = json.loads(text)
    actions = data.get("actions", []) if isinstance(data, dict) else []
    return actions if isinstance(actions, list) else []


def apply_actions(classes, actions, salts):
    by_id = {c["id"]: c for c in classes}
    for a in actions:
        if not isinstance(a, dict):
            continue
        kind = a.get("action")
        if kind == "add":
            subject = a.get("subject") if a.get("subject") in SUBJECTS else "Other"
            date, start = a.get("date"), a.get("start")
            if not (valid_date(date) and valid_time(start)):
                continue
            same = next(
                (c for c in classes
                 if c["subject"] == subject and c["date"] == date and c["start"] == start),
                None,
            )
            if same:
                same["status"] = "scheduled"
                continue
            c = {
                "id": make_id(salts.get(a.get("msg"), "x"), date, start),
                "subject": subject,
                "topic": clean(a.get("topic")),
                "topic_en": clean(a.get("topic_en")),
                "date": date,
                "start": start,
                "end": a.get("end") if valid_time(a.get("end")) else None,
                "mode": clean(a.get("mode"), 30),
                "status": "scheduled",
                "source": "telegram",
            }
            classes.append(c)
            by_id[c["id"]] = c
        elif kind in ("update", "cancel"):
            c = by_id.get(a.get("id"))
            if not c:
                continue
            if kind == "cancel":
                c["status"] = "cancelled"
                continue
            if valid_date(a.get("date")):
                c["date"] = a["date"]
            if valid_time(a.get("start")):
                c["start"] = a["start"]
            if valid_time(a.get("end")):
                c["end"] = a["end"]
            for key, limit in (("topic", 60), ("topic_en", 60), ("mode", 30)):
                if a.get(key):
                    c[key] = clean(a[key], limit)
            c["status"] = "scheduled"


def write_heartbeat(now):
    if now.weekday() != 0:
        return
    today = now.date().isoformat()
    try:
        with open(HEARTBEAT_FILE, encoding="utf-8") as f:
            if f.read().strip() == today:
                return
    except FileNotFoundError:
        pass
    with open(HEARTBEAT_FILE, "w", encoding="utf-8") as f:
        f.write(today + "\n")


def main():
    api_id = int(env("TG_API_ID"))
    api_hash = env("TG_API_HASH")
    session = env("TG_SESSION")
    gem_key = env("GEMINI_API_KEY")
    model = os.environ.get("GEMINI_MODEL", "").strip() or "gemini-flash-latest"
    wanted = parse_groups(env("TG_GROUPS"))

    now = dt.datetime.now(TZ)
    state = load_json(STATE_FILE, {"groups": {}})
    state.setdefault("groups", {})
    data = load_json(CLASSES_FILE, {"updated": None, "classes": []})
    classes = data.get("classes", [])
    before = json.dumps(classes, sort_keys=True, ensure_ascii=False)
    state_before = json.dumps(state, sort_keys=True)

    batch, salts, new_last = [], {}, {}
    client = TelegramClient(StringSession(session), api_id, api_hash)
    client.connect()
    try:
        if not client.is_user_authorized():
            print("Session is not authorized. Create a new session string.")
            sys.exit(1)
        targets = find_targets(client, wanted)
        print(f"Matched groups: {len(targets)}")
        for entity, chat_id, hint in targets:
            key = hashlib.sha1(str(chat_id).encode()).hexdigest()[:8]
            max_id, texts = fetch_new(client, entity, state["groups"].get(key, 0), now)
            new_last[key] = max_id
            for m in texts:
                idx = len(batch)
                batch.append({
                    "i": idx,
                    "subject_hint": hint,
                    "sent_at": m.date.astimezone(TZ).isoformat(timespec="minutes"),
                    "text": m.message[:1500],
                })
                salts[idx] = f"{key}:{m.id}"
    finally:
        client.disconnect()

    print(f"New messages to read: {len(batch)}")
    yesterday = (now.date() - dt.timedelta(days=1)).isoformat()
    for start in range(0, len(batch), CHUNK_SIZE):
        chunk = batch[start:start + CHUNK_SIZE]
        existing = [
            {k: c.get(k) for k in ("id", "subject", "topic", "date", "start", "status")}
            for c in classes if c["date"] >= yesterday
        ]
        payload = {"now": now.isoformat(timespec="minutes"),
                   "existing_classes": existing, "messages": chunk}
        actions = call_gemini(gem_key, model, payload)
        if actions is None:
            print("Gemini busy or rate limited. Will retry next run.")
            return
        apply_actions(classes, actions, salts)

    cutoff_date = (now.date() - dt.timedelta(days=KEEP_DAYS)).isoformat()
    classes = [c for c in classes if c["date"] >= cutoff_date]
    classes.sort(key=lambda c: (c["date"], c["start"]))
    state["groups"].update(new_last)

    after = json.dumps(classes, sort_keys=True, ensure_ascii=False)
    if after != before:
        save_json(CLASSES_FILE, {"updated": now.isoformat(timespec="minutes"), "classes": classes})
        print("classes.json updated")
    elif not os.path.exists(CLASSES_FILE):
        save_json(CLASSES_FILE, {"updated": None, "classes": []})
    if json.dumps(state, sort_keys=True) != state_before or not os.path.exists(STATE_FILE):
        save_json(STATE_FILE, state)
    write_heartbeat(now)


if __name__ == "__main__":
    try:
        main()
    except FloodWaitError:
        print("Telegram asked to wait. Will retry next run.")
    except AuthKeyDuplicatedError:
        print("Session was invalidated. Create a new session string.")
        sys.exit(1)
    except Exception as e:
        print(f"Run failed: {type(e).__name__}")
        sys.exit(1)
