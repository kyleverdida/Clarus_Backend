import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from app import database
from app.main import (
    FollowUpCreate,
    ReferralCreate,
    _get_authorized_encounter,
    _resolve_referral_patient_id,
    clinical_users,
    comparison,
    create_follow_up,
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


class ListUsersTests(unittest.TestCase):
    def test_lists_users_with_and_without_role_filter(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "test.db")
            with patch.object(database, "DB_PATH", db_path):
                database.init_db()
                admin = database.create_user(
                    full_name="Admin Example",
                    email="admin@example.test",
                    password_hash="hashed-password",
                    role="specialist",
                    is_admin=True,
                )
                worker = database.create_user(
                    full_name="Worker Example",
                    email="worker@example.test",
                    password_hash="hashed-password",
                    role="health_worker",
                )

                all_users = database.list_users()
                specialists = database.list_users(role="specialist")

        self.assertEqual(
            [user["user_id"] for user in all_users],
            [admin["user_id"], worker["user_id"]],
        )
        self.assertTrue(all_users[0]["is_admin"])
        self.assertEqual(
            [user["user_id"] for user in specialists],
            [admin["user_id"]],
        )


class SensitiveEndpointTests(unittest.TestCase):
    def test_comparison_omits_patient_identifiers(self):
        encounter = {
            "encounter_id": "encounter-1",
            "patient_id": "clinic-123",
            "patient_name": "Patient Example",
            "triage": "Refer",
        }

        with patch("app.main.get_history", return_value=[encounter]):
            rows = comparison({"user_id": "admin-1", "is_admin": True})

        self.assertEqual(
            rows,
            [{"encounter_id": "encounter-1", "triage": "Refer"}],
        )

    def test_clinical_users_returns_only_assignment_fields(self):
        users = [
            {
                "user_id": "clinician-1",
                "full_name": "Clinician One",
                "email": "clinician@example.test",
                "role": "specialist",
                "is_active": True,
                "created_at": "2026-01-01T00:00:00",
                "updated_at": "2026-01-02T00:00:00",
            },
            {
                "user_id": "inactive-1",
                "full_name": "Inactive Clinician",
                "email": "inactive@example.test",
                "role": "specialist",
                "is_active": False,
            },
            {
                "user_id": "worker-1",
                "full_name": "Health Worker",
                "email": "worker@example.test",
                "role": "health_worker",
                "is_active": True,
            },
        ]

        with patch("app.main.list_users", return_value=users):
            result = clinical_users({"user_id": "worker-2"})

        self.assertEqual(
            result,
            [
                {
                    "user_id": "clinician-1",
                    "full_name": "Clinician One",
                    "role": "specialist",
                }
            ],
        )

    def test_follow_up_creation_denies_unowned_encounter(self):
        plan = FollowUpCreate(
            patient_id="clinic-123",
            encounter_id="encounter-1",
            contact_method="Email",
            contact_value="patient@example.com",
            consent_given=True,
            return_date=date.today(),
        )
        user = {"user_id": "worker-2", "is_admin": False}
        denied = HTTPException(status_code=403, detail="No access")

        with patch(
            "app.main._get_authorized_encounter",
            side_effect=denied,
        ) as authorize:
            with patch("app.main.save_follow_up_plan") as save:
                with self.assertRaises(HTTPException) as raised:
                    create_follow_up(plan, user)

        self.assertIs(raised.exception, denied)
        authorize.assert_called_once_with("encounter-1", user)
        save.assert_not_called()

    def test_follow_up_creation_allows_owner_monitor_encounter(self):
        plan = FollowUpCreate(
            patient_id="clinic-123",
            encounter_id="encounter-1",
            contact_method="Email",
            contact_value="patient@example.com",
            consent_given=True,
            return_date=date.today(),
        )
        user = {"user_id": "worker-1", "is_admin": False}
        saved = {"follow_up_id": "follow-up-1"}

        with patch(
            "app.main._get_authorized_encounter",
            return_value={"triage": "Monitor"},
        ) as authorize:
            with patch(
                "app.main.save_follow_up_plan",
                return_value=saved,
            ) as save:
                result = create_follow_up(plan, user)

        self.assertEqual(result, saved)
        authorize.assert_called_once_with("encounter-1", user)
        save.assert_called_once()


if __name__ == "__main__":
    unittest.main()
