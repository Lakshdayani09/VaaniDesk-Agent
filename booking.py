"""Appointment rules and storage. The LLM asks; this code decides what is allowed."""
import json
import re
from datetime import datetime
from pathlib import Path

OPEN_HOUR, CLOSE_HOUR = 10, 17  # 30-minute slots, Monday to Saturday
INFO = Path(__file__).with_name("clinic_info.txt")  # edit to change answers
ALL_SLOTS = [f"{h:02d}:{m:02d}" for h in range(OPEN_HOUR, CLOSE_HOUR) for m in (0, 30)]


YES = {"yes", "yeah", "yep", "correct", "right", "confirm", "haan", "sahi",
       "हाँ", "हां", "सही", "sure", "course"}
NOT_A_PLAIN_YES = {"no", "not", "nope", "but", "instead", "wrong", "nahi",
                   "नहीं", "लेकिन", "बदल"}
CLAIMS_DONE = re.compile(
    r"\b(is|been|now|successfully|all)\s+(\w+\s+)?(booked|confirmed|cancelled|saved)\b"
    r"|(बुक|कन्फर्म|कैंसिल|रद्द|सेव)\s*(हो (गया|गई|चुक)|कर (दिया|दी))", re.IGNORECASE)


class Clinic:
    def __init__(self, path="appointments.json", now=datetime.now):
        self.path = Path(path)
        self.now = now
        self.turn = 0
        self.pending = None  # details read back to the caller, not saved yet
        self.last_saved = None
        self.earlier = None
        self.facts = None  # business facts; None means read clinic_info.txt
        self.tools = [self.check_slots, self.propose_booking, self.confirm_booking,
                      self.find_bookings, self.propose_cancel, self.confirm_cancel,
                      self.propose_reschedule]

    def _load(self) -> list:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _free(self, day: str) -> list:
        date = datetime.strptime(day, "%Y-%m-%d").date()
        now = self.now()
        if date < now.date() or date.weekday() == 6:  # past day or Sunday
            return []
        taken = {a["time"] for a in self._load() if a["day"] == day}
        return [s for s in ALL_SLOTS if s not in taken
                and (date > now.date() or s > now.strftime("%H:%M"))]

    def new_turn(self) -> None:
        self.turn += 1
        self.earlier = self.pending  # what the caller has already heard

    def _keep_turn(self) -> None:
        """Proposing the same details again must not restart the confirmation."""
        same = lambda p: {k: v for k, v in p.items() if k != "turn"}
        if self.pending and self.earlier and same(self.pending) == same(self.earlier):
            self.pending["turn"] = self.earlier["turn"]

    def answer_yes(self, text: str, hindi: bool):
        """If the caller plainly agrees, save or cancel here, without asking the LLM."""
        if not self.pending or self.pending["turn"] == self.turn:
            return None
        lower = text.lower()
        words = set(re.split(r"[\s,.!?\u0964]+", lower))
        moving = "replaces" in self.pending
        agrees = bool(words & YES) or (moving and "can change" in lower)
        veto = set(NOT_A_PLAIN_YES)
        if not moving:  # "yes, change the day" must not save a new booking
            veto |= {"change", "बदल"}
        if not agrees or words & veto or any(c.isdigit() for c in text):
            return None
        cancel = self.pending.get("action") == "cancel"
        result = self.confirm_cancel() if cancel else self.confirm_booking()
        if "error" in result:
            return None  # let the LLM explain and offer another time
        day, time = result["booking"]["day"], result["booking"]["time"]
        if result.get("replaced"):
            if hindi:
                return f"आपकी अपॉइंटमेंट अब {day} को {time} बजे है।"
            return f"Your appointment has been moved to {day} at {time}."
        if hindi:
            done = "रद्द कर दी गई है" if cancel else "बुक हो गई है"
            return f"आपकी {day} को {time} बजे की अपॉइंटमेंट {done}।"
        done = "cancelled" if cancel else "booked"
        return f"Your appointment on {day} at {time} is {done}."

    def check_claim(self, reply: str, hindi: bool) -> str:
        """Replace a reply that says something was done when nothing was."""
        unsaved = self.pending or not self.last_saved
        if not unsaved or reply.rstrip().endswith("?") or not CLAIMS_DONE.search(reply):
            return reply
        if self.pending:
            p = self.pending
            if hindi:
                return f"अभी सेव नहीं हुआ है। {p['day']}, {p['time']} बजे, क्या यह सही है?"
            return f"That is not saved yet. {p['day']} at {p['time']}, is that correct?"
        if hindi:
            return "माफ़ कीजिए, अभी कुछ सेव नहीं हुआ है। कृपया दिन और समय फिर बताइए।"
        return "Sorry, nothing has been saved yet. Please tell me the day and time again."

    def lookup(self, question: str) -> str:
        """Extra facts for this question. SqlClinic searches uploaded documents."""
        return ""

    def context(self) -> str:
        """Facts the model needs every turn."""
        text = (f" Now it is {self.now():%A %Y-%m-%d %H:%M}. The business is open Monday "
                f"to Saturday, {OPEN_HOUR}:00 to {CLOSE_HOUR}:00, and closed on Sunday.")
        if self.pending:
            details = {k: v for k, v in self.pending.items() if k != "turn"}
            text += f" Waiting for the caller to confirm: {details}."
        if self.last_saved:
            text += f" Last change saved in this call: {self.last_saved}."
        text += (" To cancel, ask for the phone number, call find_bookings, then "
                 "propose_cancel, and call confirm_cancel only after the caller agrees. "
                 "To change the time of an existing appointment, use propose_reschedule, "
                 "not propose_booking, then call confirm_booking after the caller agrees.")
        facts = self.facts
        if facts is None and INFO.exists():
            facts = INFO.read_text(encoding="utf-8")
        if facts:
            text += (" Answer questions about the business only from these facts, and "
                     f"say you do not know otherwise: {facts}")
        return text

    def check_slots(self, day: str) -> dict:
        """List free appointment times.

        Args:
            day: Date as YYYY-MM-DD.
        """
        try:
            date = datetime.strptime(day, "%Y-%m-%d").date()
            if date < self.now().date():
                return {"day": day, "free_times": [], "reason": "That date has passed."}
            if date.weekday() == 6:
                return {"day": day, "free_times": [], "reason": "Closed on Sunday."}
            return {"day": day, "free_times": self._free(day)}
        except ValueError:
            return {"error": "day must be YYYY-MM-DD"}

    def propose_booking(self, name: str, phone: str, day: str, time: str) -> dict:
        """Hold details so they can be read back to the caller. Does not save.

        Args:
            name: Caller's full name.
            phone: 10-digit mobile number.
            day: Date as YYYY-MM-DD.
            time: 24-hour time as HH:MM.
        """
        self.pending = None
        digits = "".join(c for c in phone if c.isdigit())
        if len(digits) == 12 and digits.startswith("91"):
            digits = digits[2:]
        if not name.strip():
            return {"error": "Ask for the caller's name."}
        if len(digits) != 10:
            return {"error": "Phone number must have 10 digits. Ask again."}
        free = self.check_slots(day)
        if "error" in free:
            return free
        if time not in free["free_times"]:
            return {"error": free.get("reason", "That time is not available."),
                    "free_times": free["free_times"]}
        self.pending = {"name": name.strip(), "phone": digits, "day": day,
                        "time": time, "turn": self.turn}
        self._keep_turn()
        return {"status": "not saved yet",
                "next": "Read back name, phone, day and time, then ask if correct."}

    def confirm_booking(self) -> dict:
        """Save the held booking. Call only after the caller says it is correct."""
        if not self.pending or "action" in self.pending:
            return {"error": "Nothing to confirm. Call propose_booking first."}
        if self.pending["turn"] == self.turn:
            return {"error": "The caller has not answered yet. Read it back and ask."}
        booking = {k: v for k, v in self.pending.items() if k not in ("turn", "replaces")}
        old = self.pending.get("replaces")
        if booking["time"] not in self._free(booking["day"]):
            self.pending = None
            return {"error": "That time is no longer available."}
        self._save([a for a in self._load() if a != old] + [booking])  # one write
        self.pending, self.last_saved = None, booking
        print(f"*** Saved to {self.path}: {booking}")
        return {"status": "saved", "booking": booking, "replaced": old}

    def _save(self, appointments: list) -> None:
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(appointments, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        temp.replace(self.path)  # never leaves a half-written file

    def find_bookings(self, phone: str) -> dict:
        """List upcoming appointments for a phone number.

        Args:
            phone: 10-digit mobile number.
        """
        digits = "".join(c for c in phone if c.isdigit())[-10:]
        today = self.now().strftime("%Y-%m-%d %H:%M")
        return {"bookings": [a for a in self._load() if a["phone"] == digits
                             and f"{a['day']} {a['time']}" > today]}

    def propose_cancel(self, phone: str, day: str, time: str) -> dict:
        """Hold a cancellation so it can be read back. Does not cancel yet.

        Args:
            phone: 10-digit mobile number used for the booking.
            day: Appointment date as YYYY-MM-DD.
            time: Appointment time as HH:MM.
        """
        self.pending = None
        for a in self.find_bookings(phone)["bookings"]:
            if a["day"] == day and a["time"] == time:
                self.pending = {**a, "action": "cancel", "turn": self.turn}
                return {"status": "not cancelled yet",
                        "next": "Read back the day and time, then ask to confirm."}
        return {"error": "No upcoming appointment matches."}

    def propose_reschedule(self, phone: str, old_day: str, old_time: str,
                           new_day: str, new_time: str) -> dict:
        """Hold a time change for an existing appointment. Does not save yet.

        Args:
            phone: 10-digit mobile number used for the booking.
            old_day: Current appointment date as YYYY-MM-DD.
            old_time: Current appointment time as HH:MM.
            new_day: New date as YYYY-MM-DD.
            new_time: New time as HH:MM.
        """
        self.pending = None
        for old in self.find_bookings(phone)["bookings"]:
            if old["day"] == old_day and old["time"] == old_time:
                result = self.propose_booking(old["name"], old["phone"], new_day, new_time)
                if self.pending:
                    self.pending["replaces"] = old
                    self.pending["turn"] = self.turn
                    self._keep_turn()
                    result["next"] = ("Say the old and new time, then ask if the "
                                      "change is correct.")
                return result
        return {"error": "No upcoming appointment matches."}

    def confirm_cancel(self) -> dict:
        """Cancel the held appointment. Call only after the caller agrees."""
        if not self.pending or self.pending.get("action") != "cancel":
            return {"error": "Nothing to cancel. Call propose_cancel first."}
        if self.pending["turn"] == self.turn:
            return {"error": "The caller has not answered yet. Read it back and ask."}
        booking = {k: v for k, v in self.pending.items() if k not in ("turn", "action")}
        self._save([a for a in self._load() if a != booking])
        self.pending, self.last_saved = None, {"cancelled": booking}
        print(f"*** Cancelled: {booking}")
        return {"status": "cancelled", "booking": booking}