from unittest import TestCase

from transcriber_app.errors import TranscriberUserError, TranscriptionCancelled


class ErrorTests(TestCase):
    def test_user_error_formats_optional_details(self) -> None:
        error = TranscriberUserError("Kurz", details="Technik")
        self.assertEqual(error.message, "Kurz")
        self.assertEqual(error.details, "Technik")
        self.assertEqual(str(error), "Kurz\n\nDetails:\nTechnik")

    def test_user_error_without_details_is_plain_message(self) -> None:
        self.assertEqual(str(TranscriberUserError("Kurz")), "Kurz")

    def test_cancelled_transcription_is_a_distinct_user_error(self) -> None:
        error = TranscriptionCancelled()
        self.assertIsInstance(error, TranscriberUserError)
        self.assertIn("abgebrochen", str(error))
