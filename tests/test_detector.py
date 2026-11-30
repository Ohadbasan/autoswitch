"""Comprehensive tests for autoswitch language detector."""

import unittest

from autoswitch.detector import LanguageDetector
from autoswitch.keycodes import render_keystrokes, string_to_keystrokes


class TestDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.det = LanguageDetector(min_word_length=2)
        cls.layouts = ["us", "il"]

    def _detect_intended(self, intended: str, intended_layout: str, wrong_layout: str):
        keys = string_to_keystrokes(intended, intended_layout)
        self.assertIsNotNone(keys, f"Failed to map {intended!r} under {intended_layout}")
        typed_wrong = render_keystrokes(keys, wrong_layout)
        dec = self.det.detect(keys, wrong_layout, self.layouts)
        return typed_wrong, dec

    def _detect_raw(self, typed: str, layout: str):
        keys = string_to_keystrokes(typed, layout)
        self.assertIsNotNone(keys, f"Failed to map {typed!r} under {layout}")
        return self.det.detect(keys, layout, self.layouts)

    def test_us_to_il_common_hebrew_words(self) -> None:
        intended_hebrew = [
            "שלום",
            "עולם",
            "תודה",       # starts with KEY_COMMA
            "תודה.",      # ends with KEY_SLASH
            "תודה,",      # ends with KEY_APOSTROPHE
            "בית",        # ends with KEY_COMMA
            "כיף",        # ends with KEY_SEMICOLON
            "ארץ",        # ends with KEY_DOT
            "מה",
            "לא",
            "את",
            "זה",
            "על",
            "סבבה",
            "וואלה",
            "אוקיי",
            "בסדר",
            "מצוין",
            "צ'יפס",
            'צה"ל',
            "בבית",
            "לעבוד",
            "היום",
            "עכשיו",
            "מגניב",
            "יאללה",
            "אחלה",
        ]
        for word in intended_hebrew:
            typed_wrong, dec = self._detect_intended(word, "il", "us")
            self.assertIsNotNone(
                dec, f"Expected US->IL switch for {typed_wrong!r} (intended {word!r})"
            )
            self.assertEqual(dec.to_layout, "il")
            self.assertEqual(dec.to_text, word)

    def test_il_to_us_common_english_words(self) -> None:
        intended_english = [
            "hello",
            "Hello",       # Shift+H preserved!
            "world",       # KEY_W -> ' in Hebrew
            "quick",       # KEY_Q -> / in Hebrew
            "what",        # KEY_W -> '
            "don't",       # KEY_APOSTROPHE -> , in Hebrew
            "hello,",      # KEY_COMMA -> ת in Hebrew
            "hello.",      # KEY_DOT -> ץ in Hebrew
            "the",
            "linux",
            "github",
            "python",
            "is",
            "in",
            "on",
            "we",
            "ok",
            "thanks",
            "meeting",
            "tomorrow",
            "awesome",
            "ubuntu",
            "wayland",
        ]
        for word in intended_english:
            typed_wrong, dec = self._detect_intended(word, "us", "il")
            self.assertIsNotNone(
                dec, f"Expected IL->US switch for {typed_wrong!r} (intended {word!r})"
            )
            self.assertEqual(dec.to_layout, "us")
            self.assertEqual(dec.to_text, word)

    def test_il_to_us_orthographic_fallback_typos_and_names(self) -> None:
        # Unknown English words / typos / usernames typed on Hebrew layout should STILL switch
        intended_unknown_en = [
            "helo",
            "uriva",
            "autoswitch",
            "localhost",
            "kubernetis",
            "kubernetes",
            "myproject",
            "wxyzhello",
            "quickfix",
        ]
        for word in intended_unknown_en:
            typed_wrong, dec = self._detect_intended(word, "us", "il")
            self.assertIsNotNone(
                dec, f"Expected fallback IL->US switch for {typed_wrong!r} (intended {word!r})"
            )
            self.assertEqual(dec.to_layout, "us")
            self.assertEqual(dec.to_text, word)

    def test_no_false_positives_english_and_code(self) -> None:
        keep_us = [
            "hello", "world", "linux", "ubuntu", "github", "sudo", "dont", "cant",
            "ok", "lol", "yeah", "haha", "bang",
            # Ambiguous 2-letter words (valid in both or common EN/CLI)
            "do", "go", "to", "so", "no", "hi", "at", "as", "an", "ha", "sh", "re",
            "cd", "ls", "rm", "cp", "mv", "ps", "vi", "su", "py", "js", "ts",
            "id", "ip", "db", "ui", "ux", "ai", "ml", "os", "io", "pr", "ci",
            "px", "ms", "kb", "mb", "gb", "gg", "ez", "op",
            # Code, CLI, URLs, numbers, camelCase, gibberish
            "csv", "env",
            "myVar", "getElementById", "snake_case", "user@host.com",
            "-rf", "--help", "src/main.py", "file.py", "v2", "mp4", "utf8",
            "HTTP", "JSON", "README", "asdfgh", "qwerty", "foo", "bar",
        ]
        for word in keep_us:
            dec = self._detect_raw(word, "us")
            self.assertIsNone(dec, f"False positive on US word {word!r}: got {dec}")

    def test_no_false_positives_hebrew(self) -> None:
        keep_il = [
            "שלום", "עולם", "תודה", "תודה.", "בסדר", "מה", "לא", "כן", "את",
            "זה", "על", "גם", "עם", "אם", "דם", "סבבה", "וואלה", "אוקיי",
            "יאללה", "אחלה", "צ'יפס", 'צה"ל', "בבית", "הבית", "לעבוד",
        ]
        for word in keep_il:
            dec = self._detect_raw(word, "il")
            self.assertIsNone(dec, f"False positive on IL word {word!r}: got {dec}")

    def test_back_correction_and_bilingual_boundaries(self) -> None:
        # Ambiguous & 1-letter prefix words SHOULD be back-corrected
        should_back = [
            ("fi", "us", "il"),    # כן
            ("do", "us", "il"),    # גם
            ("re", "us", "il"),    # רק
            ("bang", "us", "il"),  # נשמע
            ("עם", "il", "us"),    # go
            ("גם", "il", "us"),    # do
            ("ן", "il", "us"),     # i
            ("ש", "il", "us"),     # a
            ("דם", "il", "us"),    # so
            ("אם", "il", "us"),    # to
        ]
        for word, frm, to in should_back:
            keys = string_to_keystrokes(word, frm)
            self.assertTrue(
                self.det.should_back_correct(keys, frm, to),
                f"Expected back-correction for {word!r} ({frm}->{to})",
            )

        # Genuine mid-sentence bilingual words MUST NOT be back-corrected
        should_not_back = [
            ("על", "il", "us"),       # before 'github' in 'אני עובד על github'
            ("בבית", "il", "us"),     # Hebrew word before English word
            ("שלום", "il", "us"),
            ("github", "us", "il"),   # English word before Hebrew word
            ("love", "us", "il"),
            ("hello", "us", "il"),
        ]
        for word, frm, to in should_not_back:
            keys = string_to_keystrokes(word, frm)
            self.assertFalse(
                self.det.should_back_correct(keys, frm, to),
                f"Must NOT back-correct bilingual word {word!r} ({frm}->{to})",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
