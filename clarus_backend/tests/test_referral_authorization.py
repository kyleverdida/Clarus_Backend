import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from app import database
from app.main import (
    ReferralCreate,
    _get_authorized_encounter,
    _resolve_referral_patient_id,
)


class AuthorizedEncounterTests(unittest.TestCase):
    def setUp(self):
        self.encounter = {
            "encounter_id": "encounter-1",
            "created_by_user_id": "worker-1",
        }
        self.creator = {"user_id": "worker-1", "is_admin": False}

    @patch("app.main.get_encounter")
    def test_creator_can_access_encounter(self, get_encounter):
        get_encounter.return_value = self.encounter

        result = _get_authorized_encounter("encounter-1", self.creator)

        self.assertEqual(result, self.encounter)

    @patch("app.main.get_encounter")
    def test_other_user_cannot_access_encounter(self, get_encounter):
        get_encounter.return_value = self.encounter

        with self.assertRaises(HTTPException) as raised:
            _get_authorized_encounter(
                "encounter-1", {"user_id": "worker-2", "is_admin": False}
            )

        self.assertEqual(raised.exception.status_code, 403)

    @patch("app.main.get_encounter")
    def test_admin_can_access_any_encounter(self, get_encounter):
        get_encounter.return_value = self.encounter

        result = _get_authorized_encounter(
            "encounter-1", {"user_id": "admin-1", "is_admin": True}
        )

        self.assertEqual(result, self.encounter)

    @patch("app.main.get_encounter")
    def test_missing_encounter_returns_not_found(self, get_encounter):
        get_encounter.return_value = None

        with self.assertRaises(HTTPException) as raised:
            _get_authorized_encounter("missing", self.creator)

        self.assertEqual(raised.exception.status_code, 404)


class ReferralPatientIdTests(unittest.TestCase):
    def test_referral_request_does_not_require_patient_id_at_schema_level(self):
        request = ReferralCreate(
            encounter_id="encounter-1",
            assigned_to_user_id="clinician-1",
            consent_given=True,
        )

        self.assertIsNone(request.patient_id)

    def test_existing_encounter_id_is_used(self):
        patient_id = _resolve_referral_patient_id(
            {"patient_id": "clinic-123"}, None
        )

        self.assertEqual(patient_id, "clinic-123")

    def test_missing_encounter_id_can_be_provided_for_referral(self):
        patient_id = _resolve_referral_patient_id(
            {"patient_id": None}, " clinic-456 "
        )

        self.assertEqual(patient_id, "clinic-456")

    def test_referral_requires_patient_id_if_screening_did_not_have_one(self):
        with self.assertRaises(HTTPException) as raised:
            _resolve_referral_patient_id({"patient_id": None}, None)

        self.assertEqual(raised.exception.status_code, 422)

    def test_unknown_placeholder_is_not_a_valid_referral_identifier(self):
        with self.assertRaises(HTTPException) as raised:
            _resolve_referral_patient_id({"patient_id": None}, "Unknown")

        self.assertEqual(raised.exception.status_code, 422)

    def test_referral_cannot_change_existing_encounter_patient_id(self):
        with self.assertRaises(HTTPException) as raised:
            _resolve_referral_patient_id(
                {"patient_id": "clinic-123"}, "clinic-456"
            )

        self.assertEqual(raised.exception.status_code, 422)


class EncounterPatientNameTests(unittest.TestCase):
    def test_screening_can_be_saved_without_patient_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "test.db")
            with patch.object(database, "DB_PATH", db_path):
                database.init_db()
                encounter_id = database.save_encounter(
                    worker_name="Health Worker",
                    quality_result={"quality_pass": True, "metrics": {}},
                    dr_class="Moderate",
                    triage="Refer",
                    confidence=0.9,
                    gradcam_url="",
                    patient_id=None,
                    patient_name="Patient Example",
                )
                encounter = database.get_encounter(encounter_id)

        self.assertIsNone(encounter["patient_id"])
        self.assertEqual(encounter["patient_name"], "Patient Example")


if __name__ == "__main__":
    unittest.main()
