"""Offline tests for the booking rules."""
from datetime import datetime

from booking import Clinic

NOW = lambda: datetime(2026, 12, 26, 12, 0)  # a Saturday
DETAILS = ("Test User", "9999999999", "2026-12-28", "10:00")


def test_saves_only_after_a_new_turn(tmp_path):
    clinic = Clinic(tmp_path / "a.json", NOW)
    clinic.new_turn()
    assert clinic.propose_booking(*DETAILS)["status"] == "not saved yet"
    assert "error" in clinic.confirm_booking()  # same turn: caller has not answered
    clinic.new_turn()
    assert clinic.confirm_booking()["status"] == "saved"
    assert "10:00" not in clinic.check_slots("2026-12-28")["free_times"]


def test_rejects_bad_requests(tmp_path):
    clinic = Clinic(tmp_path / "a.json", NOW)
    assert clinic.check_slots("2026-12-27")["free_times"] == []  # Sunday
    assert "11:00" not in clinic.check_slots("2026-12-26")["free_times"]  # past
    assert "error" in clinic.propose_booking("A", "123", "2026-12-28", "10:00")
    assert "error" in clinic.check_slots("tomorrow")


def test_cancel_needs_a_new_turn(tmp_path):
    clinic = Clinic(tmp_path / "a.json", NOW)
    clinic.new_turn()
    clinic.propose_booking(*DETAILS)
    clinic.new_turn()
    clinic.confirm_booking()
    assert clinic.propose_cancel(*DETAILS[1:])["status"] == "not cancelled yet"
    assert "error" in clinic.confirm_cancel()  # same turn
    assert "error" in clinic.confirm_booking()  # a cancel cannot be saved as a booking
    clinic.new_turn()
    assert clinic.confirm_cancel()["status"] == "cancelled"
    assert clinic.find_bookings(DETAILS[1])["bookings"] == []


def test_plain_yes_saves_without_the_model(tmp_path):
    clinic = Clinic(tmp_path / "a.json", NOW)
    clinic.new_turn()
    clinic.propose_booking(*DETAILS)
    false_claim = "Your appointment is successfully booked."
    assert "not saved yet" in clinic.check_claim(false_claim, False)
    clinic.new_turn()
    assert clinic.answer_yes("No, that is not correct", False) is None
    assert clinic.answer_yes("Yes but make it 12", False) is None
    assert "booked" in clinic.answer_yes("Yeah, that's correct.", False)
    assert len(clinic.find_bookings(DETAILS[1])["bookings"]) == 1
    assert clinic.check_claim(false_claim, False) == false_claim  # now it is true


def test_claim_without_any_booking(tmp_path):
    clinic = Clinic(tmp_path / "a.json", NOW)
    assert "nothing has been saved" in clinic.check_claim("It is now confirmed.", False)
    assert "सेव नहीं" in clinic.check_claim("आपकी अपॉइंटमेंट बुक हो गई है।", True)


def test_reschedule_moves_one_appointment(tmp_path):
    clinic = Clinic(tmp_path / "a.json", NOW)
    clinic.new_turn()
    clinic.propose_booking(*DETAILS)
    clinic.new_turn()
    clinic.answer_yes("yes", False)
    clinic.new_turn()
    clinic.propose_reschedule(DETAILS[1], "2026-12-28", "10:00", "2026-12-28", "13:30")
    assert len(clinic.find_bookings(DETAILS[1])["bookings"]) == 1  # not changed yet
    clinic.new_turn()
    assert "moved" in clinic.answer_yes("that's correct", False)
    assert [a["time"] for a in clinic.find_bookings(DETAILS[1])["bookings"]] == ["13:30"]


def test_reschedule_accepts_natural_yes(tmp_path):
    for answer in ("Of course, you can change.", "Yeah, you can change."):
        clinic = Clinic(tmp_path / f"{len(answer)}.json", NOW)
        clinic.new_turn()
        clinic.propose_booking(*DETAILS)
        clinic.new_turn()
        clinic.answer_yes("yes", False)
        move = (DETAILS[1], "2026-12-28", "10:00", "2026-12-28", "16:30")
        clinic.new_turn()
        clinic.propose_reschedule(*move)
        clinic.new_turn()
        clinic.propose_reschedule(*move)  # the model repeats itself
        assert clinic.pending["turn"] == clinic.turn - 1
        assert "moved" in clinic.answer_yes(answer, False)
    assert "passed" in clinic.check_slots("2026-10-29")["reason"]