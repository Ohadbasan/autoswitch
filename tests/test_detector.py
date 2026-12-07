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
            # 1-letter + comma/dot English edit fragments / list items (never false-switch to 'קת'/'קץ'/'שת')
            "e,", "e.", "a,", "c,", "d,", "g,", "g.", "n,", "r.", "s,", "t.",
            # Code, CLI, URLs, numbers, camelCase, gibberish
            "csv", "env",
            "elad", "elad:", "itay", "erel", "liad", "ginat", "ruti",
            "myVar", "getElementById", "snake_case", "user@host.com",
            "-rf", "--help", "src/main.py", "file.py", "v2", "mp4", "utf8",
            "HTTP", "JSON", "README", "asdfgh", "qwerty", "foo", "bar",
            "jj", ":shru", ":smile", ":hover", ":wq",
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
            ("חדוא", "il", "us"),  # jsut -> just (wrong-layout + 1-edit swap typo)
            ("jj", "us", "il"),    # חח (Hebrew laughter before a Hebrew word)
            ("jjj", "us", "il"),   # חחח
            ("jjjj", "us", "il"),  # חחחח
        ]
        for word, frm, to in should_back:
            keys = string_to_keystrokes(word, frm)
            self.assertTrue(
                self.det.should_back_correct(keys, frm, to),
                f"Expected back-correction for {word!r} ({frm}->{to})",
            )
        bc_just = self.det.back_correct_keys(string_to_keystrokes("חדוא", "il"), "il", "us")
        self.assertIsNotNone(bc_just)
        self.assertEqual(render_keystrokes(bc_just, "us"), "just")

        # Genuine mid-sentence bilingual words MUST NOT be back-corrected
        should_not_back = [
            ("על", "il", "us"),       # before 'github' in 'אני עובד על github'
            ("בבית", "il", "us"),     # Hebrew word before English word
            ("שלום", "il", "us"),
            ("כמו", "il", "us"),      # maps to 'fnu' (typo of 'fun'), must stay Hebrew!
            ("חודר", "il", "us"),     # maps to 'jusr' (typo of 'just'), must stay Hebrew!
            ("github", "us", "il"),   # English word before Hebrew word
            ("love", "us", "il"),
            ("hello", "us", "il"),
            ("play", "us", "il"),
            ("too", "us", "il"),
            ("JJ", "us", "il"),       # capitalized initials must NOT back-correct to חח
            (":shru", "us", "il"),    # emoji shortcode prefix must NOT back-correct
        ]
        for word, frm, to in should_not_back:
            keys = string_to_keystrokes(word, frm)
            self.assertFalse(
                self.det.should_back_correct(keys, frm, to),
                f"Must NOT back-correct bilingual word {word!r} ({frm}->{to})",
            )

    def test_mentions_and_hashtags(self) -> None:
        # Mistyped @mentions and #hashtags must switch cleanly (even mid-sentence!)
        for intended, tgt, src in [
            ("@grok", "us", "il"),
            ("@claude", "us", "il"),
            ("@uriva", "us", "il"),
            ("@openai", "us", "il"),
            ("@grok,", "us", "il"),
            ("#python", "us", "il"),
            ("#חדשות", "il", "us"),
            ("@שלום", "il", "us"),
            (":giggle", "us", "il"),
            (":smile", "us", "il"),
            (":fire", "us", "il"),
            (":rocket", "us", "il"),
        ]:
            keys = string_to_keystrokes(intended, tgt)
            for ctx in (0, 2):
                dec = self.det.detect(keys, src, ["us", "il"], context_words=ctx)
                self.assertIsNotNone(dec, f"Expected switch for {intended!r} ({src}->{tgt}, ctx={ctx})")
                self.assertEqual(dec.to_layout, tgt)
                self.assertEqual(dec.to_text, intended)

        # Valid code decorators, directives, emails, and short handles MUST NOT false-switch
        for keep, layout in [
            ("@dataclass", "us"),
            ("@property", "us"),
            ("@override", "us"),
            ("@grok", "us"),
            ("@uriva", "us"),
            ("@ak", "us"),
            ("@user_123", "us"),
            ("user@gmail.com", "us"),
            ("#include", "us"),
            ("#define", "us"),
            ("#ifdef", "us"),
            ("#חדשות", "il"),
            (":edit", "us"),
            (":help", "us"),
            (":wq", "us"),
            (":שלום", "il"),
        ]:
            dec = self._detect_raw(keep, layout)
            self.assertIsNone(dec, f"False positive on {keep!r} [{layout}]: got {dec}")

    def test_mid_word_prefix_detection_and_safety(self) -> None:
        # Must trigger mid-word (before Space) on clearly impossible prefixes
        for intended, tgt, src in [
            ("כמובן", "il", "us"),
            ("שלום", "il", "us"),
            ("לגמרי", "il", "us"),
            ("מסוכן", "il", "us"),
            ("יודע", "il", "us"),
            ("חושב", "il", "us"),
            ("hello", "us", "il"),
            ("thanks", "us", "il"),
            ("something", "us", "il"),
            ("working", "us", "il"),
            ("@grok", "us", "il"),
            # 3-char impossible Hebrew prefixes (e.g. non-final sofit 'ם'/'ן'/'ך' from o/i/l)
            ("bob", "us", "il"),
            ("you", "us", "il"),
            ("for", "us", "il"),
            ("not", "us", "il"),
            ("lol", "us", "il"),
            ("git", "us", "il"),
            ("who", "us", "il"),
            ("how", "us", "il"),
            ("now", "us", "il"),
            ("out", "us", "il"),
            ("@bob", "us", "il"),
        ]:
            keys = string_to_keystrokes(intended, tgt)
            fired = any(
                (d := self.det.detect_prefix(keys[:k], src, ["us", "il"])) is not None
                and d.to_layout == tgt
                for k in range(3, len(keys) + 1)
            )
            self.assertTrue(fired, f"Expected mid-word prefix switch for {intended!r} ({src}->{tgt})")

        # Must NEVER falsely trigger mid-word on real English/Hebrew words, tech terms, or paths
        for safe, layout in [
            ("autoswitch", "us"),
            ("pyproject", "us"),
            ("kubectl", "us"),
            ("cloudflare", "us"),
            ("shakshuka", "us"),
            ("daemon.py", "us"),
            ("/usr/bin", "us"),
            ("@dataclass", "us"),
            ("HTTP", "us"),
            ("getElementById", "us"),
            # 3-char US CLI/tech acronyms must never mid-word trigger
            ("npx", "us"),
            ("ctx", "us"),
            ("btn", "us"),
            ("npm", "us"),
            ("afk", "us"),
            ("csv", "us"),
            ("env", "us"),
            ("sdk", "us"),
            ("tbh", "us"),
            ("pkt", "us"),
            # Real Hebrew words, 2-letter Hebrew words + comma, and geresh abbreviations
            ("כמובן", "il"),
            ("לגמרי", "il"),
            ("גם,", "il"),
            ("עם,", "il"),
            ("אם,", "il"),
            ("נם,", "il"),
            ("כן,", "il"),
            ("דק'", "il"),
            ("רש'", "il"),
            ("עמ'", "il"),
            ("מס'", "il"),
            ("צ'יפס", "il"),
            ("ג'ינס", "il"),
        ]:
            keys = string_to_keystrokes(safe, layout)
            for k in range(3, len(keys) + 1):
                d = self.det.detect_prefix(keys[:k], layout, ["us", "il"])
                self.assertIsNone(d, f"Mid-word false positive on {safe!r} at char {k}: {d}")

    def test_minor_typo_correction_rep_swap_omit_and_safety(self) -> None:
        # Must fix clear single-char repetitions, adjacent swaps, and omissions
        should_fix = [
            ("teh", "us", "the"),
            ("cna", "us", "can"),
            ("Cna", "us", "Can"),
            ("hsa", "us", "has"),
            ("hsi", "us", "his"),
            ("ehr", "us", "her"),
            ("thse", "us", "these"),
            ("Thse", "us", "These"),
            ("suers", "us", "users"),
            ("todya", "us", "today"),
            ("agani", "us", "again"),
            ("swtich", "us", "switch"),
            ("swtiched", "us", "switched"),
            ("latnecy", "us", "latency"),
            ("paylaod", "us", "payload"),
            ("tiemout", "us", "timeout"),
            ("rutnime", "us", "runtime"),
            ("baclkog", "us", "backlog"),
            ("hadnle", "us", "handle"),
            ("isntructions", "us", "instructions"),
            ("tailsacle", "us", "tailscale"),
            ("autoswtich", "us", "autoswitch"),
            ("wiregaurd", "us", "wireguard"),
            ("typescirpt", "us", "typescript"),
            ("keyborad", "us", "keyboard"),
            ("somehwere", "us", "somewhere"),
            ("shouln'dt", "us", "shouldn't"),
            ("Shouln'dt", "us", "Shouldn't"),
            ("should'nt", "us", "shouldn't"),
            ("couln'dt", "us", "couldn't"),
            ("wouln'dt", "us", "wouldn't"),
            ("do'nt", "us", "don't"),
            ("don''t", "us", "don't"),
            ("ca'nt", "us", "can't"),
            ("hav'ent", "us", "haven't"),
            ("you'er", "us", "you're"),
            ("yoru'e", "us", "you're"),
            ("we'er", "us", "we're"),
            ("i'ev", "us", "i've"),
            ("should't", "us", "shouldn't"),
            ("shouldn'tt", "us", "shouldn't"),
            ("thhe", "us", "the"),
            ("helllo", "us", "hello"),
            ("guaranteee", "us", "guarantee"),
            ("agreee", "us", "agree"),
            ("stufff", "us", "stuff"),
            ("processs", "us", "process"),
            ("woorld", "us", "world"),
            ("uninstal", "us", "uninstall"),
            ("diferent", "us", "different"),
            ("desribe", "us", "describe"),
            ("fierst", "us", "first"),
            ("switcgh", "us", "switch"),
            ("giuthub", "us", "github"),
            ("pyhthon", "us", "python"),
            ("clauide", "us", "claude"),
            ("reddiyt", "us", "reddit"),
            ("keyboadrd", "us", "keyboard"),
            ("becausde", "us", "because"),
            ("subsicriptions", "us", "subscriptions"),
            ("documenitation", "us", "documentation"),
            ("configurartion", "us", "configuration"),
            ("notificiations", "us", "notifications"),
            ("dfidn't", "us", "didn't"),
            ("fdidn't", "us", "didn't"),
            ("can'yt", "us", "can't"),
            ("shouldn'rt", "us", "shouldn't"),
            ("tis'", "us", "it's"),
            ("Tis'", "us", "It's"),
            ("its'", "us", "it's"),
            ("dont'", "us", "don't"),
            ("thats'", "us", "that's"),
            ("im'", "us", "i'm"),
            ("Im'", "us", "I'm"),
            ("lets'", "us", "let's"),
            ("agetns.md", "us", "agents.md"),
            ("cnofig.json", "us", "config.json"),
            ("servre.py", "us", "server.py"),
            ("cnetralie", "us", "centralize"),
            ("cnetralize", "us", "centralize"),
            ("subscirptions", "us", "subscriptions"),
            ("comunicatoin", "us", "communication"),
            ("expeirnece", "us", "experience"),
            ("epxerienmt", "us", "experiment"),
            ("experienmt", "us", "experiment"),
            ("dcomuenttaion", "us", "documentation"),
            ("imlpementtaion", "us", "implementation"),
            ("senstence:", "us", "sentence:"),
            ("senstrence:", "us", "sentence:"),
            ("sentec:", "us", "sentence:"),
            ("sentce", "us", "sentence"),
            ("expernce", "us", "experience"),
            ("langug", "us", "language"),
            ("sexpected.", "us", "expected."),
            ("tfast", "us", "fast"),
            ("eright?", "us", "right?"),
            ("p[olymarket", "us", "polymarket"),
            ("p[roblem", "us", "problem"),
            ("p[lease", "us", "please"),
            ("l;ike", "us", "like"),
            ("reall;y", "us", "really"),
            ("let;'s", "us", "let's"),
            ("let';s", "us", "let's"),
            ("don;'t", "us", "don't"),
            ("it;'s", "us", "it's"),
            ("I;'m", "us", "I'm"),
            ("Let;'s", "us", "Let's"),
            ("toekn", "us", "token"),
            ("inptu", "us", "input"),
            ("pathc", "us", "patch"),
            ("fethc", "us", "fetch"),
            ("stakc", "us", "stack"),
            ("queyr", "us", "query"),
            ("lsits", "us", "lists"),
            ("slakc", "us", "slack"),
            ("proyx", "us", "proxy"),
            ("theis", "us", "this"),
            ("wirth", "us", "with"),
            ("tjat", "us", "that"),
            ("wjen", "us", "when"),
            ("becsuse", "us", "because"),
            ("corrwct", "us", "correct"),
            ("expecyed", "us", "expected"),
            ("somethibg", "us", "something"),
            ("sentebce", "us", "sentence"),
            ("thibk", "us", "think"),
            ("maintentce", "us", "maintenance"),
            ("maintenace", "us", "maintenance"),
            ("maintenence", "us", "maintenance"),
            ("feroget", "us", "forget"),
            ("ferogets", "us", "forgets"),
            ("ferogetting", "us", "forgetting"),
            ("filaing", "us", "failing"),
            ("bferore", "us", "before"),
            ("swtiich", "us", "switch"),
            ("swticgh", "us", "switch"),
            ("porlbem", "us", "problem"),
            ("beucase", "us", "because"),
            ("wroknig", "us", "working"),
            ("lok", "us", "look"),
            ("wil", "us", "will"),
            ("wel", "us", "well"),
            ("wek", "us", "week"),
            ("fod", "us", "food"),
            ("correcT:", "us", "correct:"),
            ("CorrecT:", "us", "Correct:"),
            ("don'T:", "us", "don't:"),
            ("THis", "us", "This"),
            ("HEllo", "us", "Hello"),
            ("THe", "us", "The"),
            ("dillema", "us", "dilemma"),
            ("Dillema,", "us", "Dilemma,"),
            ("knowledgable", "us", "knowledgeable"),
            ("tommorow", "us", "tomorrow"),
            ("neccesary", "us", "necessary"),
            ("proffesional", "us", "professional"),
            ("acommodate", "us", "accommodate"),
            ("reccomend", "us", "recommend"),
            ("milennium", "us", "millennium"),
            ("definately", "us", "definitely"),
            ("seperate", "us", "separate"),
            ("accomodate", "us", "accommodate"),
            ("recieve", "us", "receive"),
            ("untill", "us", "until"),
            ("Teh", "us", "The"),
            ("Swtich,", "us", "Switch,"),
            ("שלוום", "il", "שלום"),
            ("כמובבן", "il", "כמובן"),
            ("תדוה", "il", "תודה"),
            ("שלםו", "il", "שלום"),
            ("לגמי", "il", "לגמרי"),
            ("בסדגר", "il", "בסדר"),
            ("יכויל", "il", "יכול"),
            ("אנמשים", "il", "אנשים"),
            ("ביכף", "il", "בכיף"),
            ("ראשוינת", "il", "ראשונית"),
            ("בתאילדנ", "il", "בתאילנד"),
            ("מתעינין", "il", "מתעניין"),
            ("מולשם,", "il", "מושלם,"),
            ("הורגץת", "il", "הורגת"),
            ("שלוןם", "il", "שלום"),
            ("בבבקשה", "il", "בבקשה"),
            ("ככבר", "il", "כבר"),
            ("לככל", "il", "לכל"),
            ("צרייך", "il", "צריך"),
            ("לההיות", "il", "להיות"),
            ("שסתצם", "il", "שסתם"),
            ("סתצם", "il", "סתם"),
            ("אינ", "il", "אני"),
            ("עודמ", "il", "עומד"),
            ("ללכ", "il", "לכל"),
            ("והמ", "il", "ומה"),
            ("צריכ", "il", "צריכה"),
            ("באמצ", "il", "באמצע"),
            ("אנחנ", "il", "אנחנו"),
            ("איחנטרקציה", "il", "אינטרקציה"),
            ("אפליחקציה", "il", "אפליקציה"),
            ("אינפוחרמציה", "il", "אינפורמציה"),
            ("טכנולוחגיה", "il", "טכנולוגיה"),
        ]
        for typo, lay, expected in should_fix:
            keys = string_to_keystrokes(typo, lay)
            res = self.det.suggest_minor_typo(keys, lay)
            self.assertIsNotNone(res, f"Expected minor typo fix for {typo!r} [{lay}] -> {expected!r}")
            self.assertEqual(res.to_text, expected)

        # Must NEVER touch valid words, slang, elongations, tech tokens, names, or code
        must_keep = [
            ("nooo", "us"), ("sooo", "us"), ("oof", "us"), ("form", "us"), ("thee", "us"),
            ("foo;'bar", "us"), ("a;'s", "us"), ("x;'y", "us"),
            ("autoswitch", "us"), ("opencode", "us"), ("tailscale", "us"), ("alacritty", "us"), ("kubectl", "us"), ("uriva", "us"),
            ("uinput", "us"), ("fstring", "us"), ("vtable", "us"), ("devs", "us"), ("bobs", "us"),
            ("grok", "us"), ("plz", "us"), ("tbh", "us"), ("ctrl", "us"), ("HTTP", "us"),
            ("myVar", "us"), ("foo", "us"), ("שלוםםם", "il"), ("חחחח", "il"), ("סבבה", "il"),
            ("shouldn't", "us"), ("don't", "us"), ("uri's", "us"), ("hat's", "us"), ("her's", "us"),
            ("app's", "us"), ("o'clock", "us"), ("y'all", "us"), ("ma'am", "us"), ("o'connor", "us"),
            ("users'", "us"), ("friends'", "us"), ("chris'", "us"), ("boss'", "us"), ("'tis'", "us"), ("'dont'", "us"),
            ("gsettings", "us"), ("daemon.py", "us"), ("pyproject.toml", "us"), ("README.md", "us"),
            ("evdev.py", "us"), ("self.py", "us"), ("os.path", "us"),
            ("prompt2bot", "us"), ("myVar:", "us"), ("macOS:", "us"), ("iOS:", "us"),
            ("OpenAI:", "us"), ("HTTP:", "us"), ("correcT", "us"), ("pointY:", "us"),
            ("varA:", "us"), ("nodeX:", "us"), ("TVs", "us"), ("PCs", "us"), ("IDs", "us"),
            ("MHz", "us"), ("GHz", "us"), ("OSes", "us"), ("ADs", "us"), ("ITs", "us"),
            ("tok", "us"), ("dor", "us"), ("tal", "us"), ("fal", "us"), ("wal", "us"),
            ("dep", "us"), ("sem", "us"), ("god", "us"), ("ned", "us"), ("gh", "us"),
            ("porpoised", "us"), ("xserver", "us"), ("postgre", "us"), ("gabbles", "us"),
            ("fgets", "us"), ("fclose", "us"), ("fstat", "us"), ("rtime", "us"),
            ("readv", "us"), ("vcode", "us"), ("Theis", "us"), ("Wirth", "us"),
            ("amd", "us"), ("fadt", "us"), ("thinkg", "us"), ("thnk", "us"),
            ("p[x", "us"), ("dp[idx", "us"), ("map[key", "us"), ("arr[i]", "us"),
            ("foo;bar", "us"), ("out;put", "us"), ("[polymarket", "us"),
            # Transliterated Hebrew names / Heblish / international names & real English words
            ("elad", "us"), ("elad:", "us"), ("Elad:", "us"), ("itay", "us"), ("Itay", "us"),
            ("erel", "us"), ("liad", "us"), ("ginat", "us"), ("ruti", "us"), ("valev", "us"),
            ("beseder", "us"), ("shtein", "us"), ("techina", "us"),
            ("davi", "us"), ("amil", "us"), ("eben", "us"), ("leda", "us"), ("noe", "us"),
            ("acme", "us"), ("veer", "us"), ("untied", "us"), ("minuet", "us"), ("fromm", "us"),
            ("CNA", "us"), ("HSA", "us"), ("HSI", "us"), ("EHR", "us"),
            ("gte", "us"), ("nwo", "us"), ("blankest", "us"), ("contuses", "us"),
            ("sanserif", "us"), ("tinseled", "us"),
            ("פופ", "il"), ("ראפ", "il"), ("טיפ", "il"), ("ליפ", "il"),
            ("וואלה", "il"), ("אורי", "il"), ("לשום", "il"),
            # Real Hebrew inflections / slang / proclitics must NEVER be overcorrected
            ("הוטרגת", "il"), ("הוטרדת", "il"), ("הוחלפת", "il"), ("הוטבעת", "il"),
            ("הוסרת", "il"), ("הוחזרת", "il"), ("בהתקשורת", "il"), ("בשעבר", "il"),
            ("ממשתמשים", "il"), ("התשקורת", "il"), ("חורז", "il"), ("סיבב", "il"),
            ("אישש", "il"), ("ממחשב", "il"), ("ששלחתי", "il"), ("בבלוג", "il"),
            ("ללקוחה", "il"), ("ככולם", "il"), ("ככלל", "il"), ("ככזה", "il"),
            ("גבוהו", "il"),
        ]
        for word, lay in must_keep:
            keys = string_to_keystrokes(word, lay)
            res = self.det.suggest_minor_typo(keys, lay)
            self.assertIsNone(res, f"False positive typo fix on {word!r} [{lay}]: {res}")

        # 1-char shifted space across two adjacent words (e.g. 'creat ebias' -> 'create bias')
        space_fix = [
            ("creat", "ebias", "us", "create bias"),
            ("mak", "esure", "us", "make sure"),
            ("wor", "kwith", "us", "work with"),
            ("workw", "ith", "us", "work with"),
            ("firs", "ttime", "us", "first time"),
            ("goodi", "dea,", "us", "good idea,"),
            ("didn", "ot", "us", "did not"),
            ("doesn", "ot", "us", "does not"),
            ("isn", "ot", "us", "is not"),
            ("tha", "tis", "us", "that is"),
            ("thi", "sis", "us", "this is"),
            ("an", "dthe", "us", "and the"),
            ("i", "nthe", "us", "in the"),
            ("o", "fthe", "us", "of the"),
            ("t", "othe", "us", "to the"),
            ("can", "t", "us", "can't"),
            ("don", "t", "us", "don't"),
            ("didn", "t", "us", "didn't"),
            ("shouldn", "t", "us", "shouldn't"),
            ("Can", "t", "us", "Can't"),
            ("a", "nother", "us", "another"),
            ("A", "nother", "us", "Another"),
            ("to", "gether", "us", "together"),
            ("be", "tween", "us", "between"),
            ("a", "lmost", "us", "almost"),
            ("a", "gainst", "us", "against"),
            ("rep", "ort", "us", "report"),
            ("pro", "blem", "us", "problem"),
            ("שלו", "םעולם", "il", "שלום עולם"),
            ("לגמר", "ינכון", "il", "לגמרי נכון"),
        ]
        for w1, w2, lay, expected in space_fix:
            k1 = string_to_keystrokes(w1, lay)
            k2 = string_to_keystrokes(w2, lay)
            res = self.det.suggest_space_shift_typo(k1, k2, lay)
            self.assertIsNotNone(res, f"Expected space-shift fix for {w1!r} {w2!r} [{lay}]")
            self.assertEqual(res.to_text, expected)

        for w1, w2, lay in [
            ("install", "uinput", "us"),
            ("use", "evdev", "us"),
            ("run", "autoswitch", "us"),
            ("hi", "uriva", "us"),
            ("use", "npx", "us"),
            ("hello", "world", "us"),
            ("a", "lot", "us"),
            ("a", "part", "us"),
            ("a", "round", "us"),
            ("a", "way", "us"),
            ("a", "gent", "us"),
            ("in", "to", "us"),
            ("with", "out", "us"),
            ("some", "one", "us"),
            ("re", "port", "us"),
            ("fo", "r", "us"),
        ]:
            k1 = string_to_keystrokes(w1, lay)
            k2 = string_to_keystrokes(w2, lay)
            self.assertIsNone(
                self.det.suggest_space_shift_typo(k1, k2, lay),
                f"False positive space-shift fix on {w1!r} {w2!r}",
            )

        # Missing-space split across two merged high-frequency words (e.g. 'thisnew' -> 'this new')
        split_fix = [
            ("thisnew", "us", "this new"),
            ("Thisnew", "us", "This new"),
            ("thisfeature", "us", "this feature"),
            ("thisbug", "us", "this bug"),
            ("thisis", "us", "this is"),
            ("ofthe", "us", "of the"),
            ("inthe", "us", "in the"),
            ("tothe", "us", "to the"),
            ("andthe", "us", "and the"),
            ("thatis", "us", "that is"),
            ("aboutthis", "us", "about this"),
            ("fixthis", "us", "fix this"),
            ("wantto", "us", "want to"),
            ("haveto", "us", "have to"),
            ("goingto", "us", "going to"),
            ("needto", "us", "need to"),
            ("theyare", "us", "they are"),
            ("doesnot", "us", "does not"),
            ("isnot", "us", "is not"),
            ("reallyknowledgable", "us", "really knowledgeable"),
            ("reallygood", "us", "really good"),
            ("veryimportant", "us", "very important"),
            ("actuallyworking", "us", "actually working"),
            ("thesntence", "us", "the sentence"),
            ("theproblm", "us", "the problem"),
            ("themessge", "us", "the message"),
            ("thisswtich", "us", "this switch"),
            ("reallyimprtant", "us", "really important"),
            ("שלוםעולם", "il", "שלום עולם"),
            ("אניחושב", "il", "אני חושב"),
            ("איןבעיה", "il", "אין בעיה"),
            ("תודהרבה", "il", "תודה רבה"),
            ("גםאני", "il", "גם אני"),
            ("איךזה", "il", "איך זה"),
            ("רקרגע", "il", "רק רגע"),
            ("עודמעט", "il", "עוד מעט"),
        ]
        for merged, lay, expected in split_fix:
            keys = string_to_keystrokes(merged, lay)
            res = self.det.suggest_missing_space_typo(keys, lay)
            self.assertIsNotNone(res, f"Expected missing-space split for {merged!r} [{lay}] -> {expected!r}")
            self.assertEqual(res.to_text, expected)

        # Must NEVER split real words, tech compounds, or code keywords/operators
        must_not_split = [
            ("tailscale", "us"), ("autoswitch", "us"), ("wireguard", "us"), ("opencode", "us"),
            ("typescript", "us"), ("worktree", "us"), ("websearch", "us"), ("backend", "us"),
            ("frontend", "us"), ("endpoint", "us"), ("localhost", "us"), ("filename", "us"),
            ("newline", "us"), ("whitespace", "us"), ("backspace", "us"), ("passthrough", "us"),
            ("typeof", "us"), ("sizeof", "us"), ("nameof", "us"), ("oneof", "us"), ("anyof", "us"),
            ("allof", "us"), ("isspace", "us"), ("isfile", "us"), ("islower", "us"), ("foreach", "us"),
            ("forall", "us"), ("forloop", "us"), ("init", "us"), ("asin", "us"), ("todo", "us"), ("readme", "us"),
            ("fixme", "us"), ("cannot", "us"), ("without", "us"), ("within", "us"), ("outreach", "us"),
            ("something", "us"), ("somewhere", "us"), ("therefore", "us"), ("otherwise", "us"),
            ("outdoes", "us"), ("overdoes", "us"), ("whereon", "us"), ("hereabout", "us"),
            ("שלום", "il"), ("בסדר", "il"), ("לגמרי", "il"), ("מחשבים", "il"), ("בישראל", "il"),
        ]
        for safe_w, lay in must_not_split:
            keys = string_to_keystrokes(safe_w, lay)
            res = self.det.suggest_missing_space_typo(keys, lay)
            self.assertIsNone(res, f"False positive missing-space split on {safe_w!r} [{lay}]: {res}")

        # Contextual disambiguation (lookbehind & 1-word lookahead back-correction)
        ctx_fix = [
            ("i", "thnk", "think", False),
            ("don't", "thnk", "think", False),
            ("i", "thinkg", "think", False),
            ("this", "thinkg", "thing", False),
            ("as", "fadt", "fast", False),
            ("in", "fadt", "fact", False),
            ("beginning", "onf", "of", False),
            ("thnk", "you", "thank you", True),
            ("thnk", "about", "think about", True),
            ("thinkg", "is", "thing is", True),
            ("thinkg", "about", "think about", True),
            ("fadt", "as", "fast as", True),
            ("fadt", "that", "fact that", True),
            ("amd", "the", "and the", True),
            ("amd", "i", "and i", True),
            ("amd", "when", "and when", True),
            ("som", "now", "so now", True),
            ("som", "i", "so i", True),
            ("som", "we", "so we", True),
            ("som", "more", "some more", True),
            ("som", "of", "some of", True),
            ("for", "yu", "you", False),
            ("thank", "yu", "you", False),
            ("yu", "can", "you can", True),
            ("yu", "know", "you know", True),
        ]
        for w1, w2, expected, exp_replaces_prev in ctx_fix:
            k1 = string_to_keystrokes(w1, "us")
            k2 = string_to_keystrokes(w2, "us")
            res = self.det.suggest_context_typo(k1, k2, "us")
            self.assertIsNotNone(res, f"Expected context typo fix for {w1!r} {w2!r}")
            dec, replaces_prev = res
            self.assertEqual(dec.to_text, expected)
            self.assertEqual(replaces_prev, exp_replaces_prev)

        for w1, w2 in [
            ("amd", "gpu"),
            ("amd", "ryzen"),
            ("amd", "also"),
            ("AMD", "the"),
            ("SOM", "now"),
            ("for", "Yu"),
            ("Yu", "can"),
            ("hello", "world"),
        ]:
            k1 = string_to_keystrokes(w1, "us")
            k2 = string_to_keystrokes(w2, "us")
            self.assertIsNone(
                self.det.suggest_context_typo(k1, k2, "us"),
                f"False positive context typo fix on {w1!r} {w2!r}",
            )

    def test_slash_commands_typed_in_hebrew_switch_to_us(self) -> None:
        """Slash commands typed while stuck in Hebrew (e.g. `.מק'` -> `/new`, `.יקךפ` -> `/help`)
        must switch cleanly both on word boundary and live mid-word, while keeping `.שלום`, `...שלום`,
        and Unix paths in US (`/etc`, `/usr`, `/new`) untouched."""
        for cmd in [
            "/new", "/help", "/clear", "/exit", "/quit", "/compact", "/status",
            "/model", "/init", "/diff", "/fix", "/commit", "/reset",
            "/bug", "/run", "/set", "/get", "/push", "/chat",
        ]:
            keys = string_to_keystrokes(cmd, "us")
            res = self.det.detect(keys, "il", ["us", "il"])
            self.assertIsNotNone(res, f"Expected slash command switch for {cmd!r}")
            self.assertEqual(res.to_layout, "us")
            self.assertEqual(res.to_text, cmd)

        # Live mid-word detection before Space/Enter (including commands whose Hebrew core is attested, e.g. `.נוע` -> `/bug`)
        for cmd in ["/new", "/bug", "/run", "/set", "/get", "/push", "/chat"]:
            cmd_keys = string_to_keystrokes(cmd, "us")
            pref = self.det.detect_prefix(cmd_keys, "il", ["us", "il"])
            self.assertIsNotNone(pref, f"Expected live mid-word slash switch for {cmd!r}")
            self.assertEqual(pref.to_layout, "us")
            self.assertEqual(pref.to_text, cmd)

        # Safety: accidental leading '.' before real Hebrew words or ellipsis must NOT switch
        slash_key = string_to_keystrokes("/", "us")
        for hw in ["שלום", "תודה", "לגמרי", "אחלה", "שניר"]:
            keys = slash_key + string_to_keystrokes(hw, "il")
            self.assertIsNone(self.det.detect(keys, "il", ["us", "il"]), f"False positive on .{hw}")
            self.assertIsNone(self.det.detect_prefix(keys, "il", ["us", "il"]), f"Mid-word FP on .{hw}")
        ellipsis_keys = slash_key * 3 + string_to_keystrokes("שלום", "il")
        self.assertIsNone(self.det.detect(ellipsis_keys, "il", ["us", "il"]))

        # Safety: slash commands and Unix paths typed in US must NEVER switch to Hebrew
        for path in ["/new", "/etc", "/usr", "/var", "/bin", "/tmp", "/home"]:
            keys = string_to_keystrokes(path, "us")
            self.assertIsNone(self.det.detect(keys, "us", ["us", "il"]), f"False positive on US {path}")

    def test_joint_multi_word_sequence_detection_and_safety(self) -> None:
        """Joint Bayesian multi-word detection catches 2-word wrong-layout phrases where
        neither word crosses single-word threshold alone (e.g. 'guss purr' -> 'עודד פורר',
        'nh pv' -> 'מי פה', 'vo pv' -> 'הם פה', 'ha kv' -> 'יש לה'), while never false-triggering
        on real English phrases ('ha ha', 'go go', 'cat purr', 'ac dc', 'pr ci')."""
        for intended_he in ["עודד פורר", "מי פה", "הם פה", "יש לה", "עד כה", "אמא באה", "אדון שלם"]:
            word_keys = [string_to_keystrokes(w, "il") for w in intended_he.split()]
            dec = self.det.detect_sequence(word_keys, "us", ["us", "il"])
            self.assertIsNotNone(dec, f"Expected sequence switch for {intended_he!r}")
            self.assertEqual(dec.to_layout, "il")
            self.assertEqual(dec.to_text, intended_he)

        # Mid-word Path C also catches catastrophically improbable US prefixes whose full Hebrew word is attested
        for us_typed, expected_he in [("tfkx", "אכלס"), ("euabhr", "קושניר"), ("khcrni", "ליברמן")]:
            keys = string_to_keystrokes(us_typed, "us")
            dec = self.det.detect_prefix(keys, "us", ["us", "il"])
            self.assertIsNotNone(dec, f"Expected live mid-word switch for {us_typed!r} -> {expected_he!r}")
            self.assertEqual(dec.to_layout, "il")
            self.assertEqual(dec.to_text, expected_he)

        # Safety: real English phrases & tech terms must NEVER trigger sequence or Path C switches
        for safe_phrase in ["ha ha", "go go", "cat purr", "my purr", "drug guns", "ac dc", "tv hd", "pr ci"]:
            word_keys = [string_to_keystrokes(w, "us") for w in safe_phrase.split()]
            self.assertIsNone(
                self.det.detect_sequence(word_keys, "us", ["us", "il"]),
                f"False positive sequence switch on {safe_phrase!r}",
            )
        for safe_tech in ["nvtop", "gsettings", "xwayland", "journalctl"]:
            keys = string_to_keystrokes(safe_tech, "us")
            for k in range(3, len(keys) + 1):
                self.assertIsNone(
                    self.det.detect_prefix(keys[:k], "us", ["us", "il"]),
                    f"False positive mid-word switch on {safe_tech!r} at {k}",
                )

    def test_lead_nonadj_tech_compound_double_fatfinger_and_ou_context(self) -> None:
        """Regression + safety tests for Reports #4–#7:
        - Non-adjacent stray leading letter ('wbeing' -> 'being', 'wthat' -> 'that', 'wfrom' -> 'from')
        - Tech-suffix compounds ('isntantdb' -> 'instantdb', 'fasatpi' -> 'fastapi', 'locladb' -> 'localdb')
        - Double non-consecutive adjacent-key fat-finger ('topklen' -> 'token', 'swiotcgh' -> 'switch')
        - Contextual lowercase 'ou' -> 'you' ('ou don't' -> 'you don't', 'thank ou' -> 'you')."""
        for typed, expected in [
            ("wbeing", "being"),
            ("Wbeing", "Being"),
            ("wthat", "that"),
            ("wfrom", "from"),
            ("bthere", "there"),
            ("olately", "lately"),
            ("isntantdb", "instantdb"),
            ("fasatpi", "fastapi"),
            ("locladb", "localdb"),
            ("chratjs", "chartjs"),
            ("topklen", "token"),
            ("swiotcgh", "switch"),
            ("prtoblerm", "problem"),
            ("comnpuiter", "computer"),
            ("mressagre", "message"),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
            self.assertIsNotNone(res, f"Expected typo fix for {typed!r} -> {expected!r}")
            self.assertEqual(res.to_text, expected)

        # Safety: tech prefixes, capitalized names, valid tech compounds, and 'ou'/'OU' alone stay untouched
        for safe in [
            "uinput", "cgroups", "cgroup", "qsort", "bsearch", "pkill", "pthreads", "fstring",
            "jquery", "iphone", "ebook", "zshell", "Hwhite", "Wblack", "Lyoung",
            "xserver", "xclient", "zstream", "wstring", "wstream", "ostream", "plighting",
            "instantdb", "duckdb", "vectordb", "threejs", "nextjs", "fastapi", "localdb", "webgpu",
            "bucksaw", "ou", "OU",
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                f"False positive typo fix on {safe!r}",
            )

        # Space-shift Tier 2: 'weh ave' -> 'we have' (while protecting real street names like 'park ave')
        res_weh = self.det.suggest_space_shift_typo(
            string_to_keystrokes("weh", "us"), string_to_keystrokes("ave", "us"), "us"
        )
        self.assertIsNotNone(res_weh)
        self.assertEqual(res_weh.to_text, "we have")
        for w1, w2 in [("park", "ave"), ("fifth", "ave"), ("oak", "ave"), ("the", "ave"), ("we", "ave")]:
            self.assertIsNone(
                self.det.suggest_space_shift_typo(
                    string_to_keystrokes(w1, "us"), string_to_keystrokes(w2, "us"), "us"
                ),
                f"False positive space-shift on {w1!r} {w2!r}",
            )

        # Contextual lowercase 'ou' -> 'you' (never touches 'way ou', 'go ou', 'OU', 'Ou', 'ou guys')
        for w1, w2, expected_text, expected_prev in [
            ("ou", "don't", "you don't", True),
            ("ou", "can", "you can", True),
            ("ou", "are", "you are", True),
            ("thank", "ou", "you", False),
            ("can", "ou", "you", False),
        ]:
            res = self.det.suggest_context_typo(
                string_to_keystrokes(w1, "us"), string_to_keystrokes(w2, "us"), "us"
            )
            self.assertIsNotNone(res, f"Expected context fix for {w1!r} {w2!r}")
            self.assertEqual(res[0].to_text, expected_text)
            self.assertEqual(res[1], expected_prev)

        for w1, w2 in [
            ("way", "ou"),
            ("go", "ou"),
            ("find", "ou"),
            ("OU", "don't"),
            ("Ou", "don't"),
            ("ou", "guys"),
            ("ou", "all"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1, "us"), string_to_keystrokes(w2, "us"), "us"
                ),
                f"False positive context fix on {w1!r} {w2!r}",
            )

    def test_apos_s_contractions_6char_double_insert_and_7char_swap_omit(self) -> None:
        """Regression + safety tests for `'s` contraction typos (`waht's` -> `what's`),
        6-char double-insertion (`sopmoe` -> `some`), and 7-char swap+omission (`lknedin` -> `linkedin`)."""
        for typed, expected in [
            ("waht's", "what's"),
            ("Waht's", "What's"),
            ("waht's?", "what's?"),
            ("taht's", "that's"),
            ("thta's", "that's"),
            ("whta's", "what's"),
            ("tehre's", "there's"),
            ("wehre's", "where's"),
            ("hree's", "here's"),
            ("hwo's", "who's"),
            ("seh's", "she's"),
            ("someoen's", "someone's"),
            ("tdoay's", "today's"),
            ("it''s", "it's"),
            ("that''s", "that's"),
            ("what''s", "what's"),
            ("let''s", "let's"),
            ("sopmoe", "some"),
            ("thaqtr", "that"),
            ("wiythj", "with"),
            ("fropmn", "from"),
            ("whsaty", "what"),
            ("thsius", "this"),
            ("lknedin", "linkedin"),
            ("prbolms", "problems"),
            ("mssaegs", "messages"),
            ("paltfrm", "platform"),
            ("encyption", "encryption"),
            ("corect", "correct"),
            ("corect)", "correct)"),
            ("beter", "better"),
            ("ofice", "office"),
            ("efect", "effect"),
            ("folow", "follow"),
            ("hapen", "happen"),
            ("adition", "addition"),
            ("imediate", "immediate"),
            ("ppor", "poor"),
            ("Ppor", "Poor"),
            ("llok", "look"),
            ("bbok", "book"),
            ("ggod", "good"),
            ("ffod", "food"),
            ("sstil", "still"),
            ("fllor", "floor"),
            ("hhelo", "hello"),
            ("delte", "delete"),
            ("buttn", "button"),
            ("flter", "filter"),
            ("servr", "server"),
            ("thiss", "this"),
            ("forr", "for"),
            ("likee", "like"),
            ("aree", "are"),
            ("froom", "from"),
            ("srtat", "start"),
            ("wlka", "walk"),
            ("htru", "thru"),
            ("wthi", "with"),
            ("bcka", "back"),
            ("wnta", "want"),
            ("tkea", "take"),
            ("mkea", "make"),
            ("fsirt", "first"),
            ("tnhik", "think"),
            ("abtou", "about"),
            ("smlla", "small"),
            ("myt", "my"),
            ("myu", "my"),
            ("myg", "my"),
            ("inb", "in"),
            ("ofg", "of"),
            ("onb", "on"),
            ("dupate", "update"),
            ("udapte", "update"),
            ("ldeete", "delete"),
            ("ecrate", "create"),
            ("rsever", "server"),
            ("achnge", "change"),
            ("fbeore", "before"),
            ("walays", "always"),
            ("dekstop", "desktop"),
            ("meail", "email"),
            ("emial", "email"),
            ("mty", "my"),
            ("aqs", "as"),
            ("bgy", "by"),
            ("ijt", "it"),
            ("wqe", "we"),
            ("gemiin", "gemini"),
            ("withdrawas", "withdrawals"),
            ("higlihgtes", "highlights"),
            ("higlhigtes", "highlights"),
            ("enterpuenrer", "entrepreneur"),
            ("basicall", "basically"),
            ("specificall", "specifically"),
            ("automaticall", "automatically"),
            ("m,ake", "make"),
            ("k,now", "know"),
            ("wor,k", "work"),
            ("fro,m", "from"),
            ("neverinnd", "nevermind"),
            ("mesage", "message"),
            ("especialy", "especially"),
            ("conveiton", "convention"),
            ("ehre", "here"),
            ("donw", "down"),
            ("jnot", "not"),
            ("dfor", "for"),
            ("uyou", "you"),
            ("sacn", "scan"),
            ("csah", "cash"),
            ("taem", "team"),
            ("opur", "our"),
            ("thge", "the"),
            ("fopr", "for"),
            ("anmd", "and"),
            ("arfe", "are"),
            ("yoyu", "you"),
            ("cluodfalre", "cloudflare"),
            ("jaavscirpt", "javascript"),
            ("tyepscirpt", "typescript"),
            ("kuebrneets", "kubernetes"),
            ("menaingulf", "meaningful"),
            ("fitler", "filter"),
            ("peolpe", "people"),
            ("reveiw", "review"),
            ("desgin", "design"),
            ("woont", "won't"),
            ("wontt", "won't"),
            ("doont", "don't"),
            ("caant", "can't"),
            ("isntt", "isn't"),
            ("osomeone", "someone"),
            ("basicaly", "basically"),
            ("actualy", "actually"),
            ("whyu", "why"),
            ("notg", "not"),
            ("cldouflare", "cloudflare"),
            ("swiope", "swipe"),
            ("dssktop", "desktop"),
            ("vemuies", "venues"),
            ("performers/vemuies", "performers/venues"),
            ("status/nexxt", "status/next"),
            ("before/atfer", "before/after"),
            ("suggggeestions", "suggestions"),
            ("commmmments", "comments"),
            ("probbbaably", "probably"),
            ("mistrake", "mistake"),
            ("mistrake)", "mistake)"),
            ("artricle", "article"),
            ("systerms", "systems"),
            ("centrury", "century"),
            ("ncie", "nice"),
            ("hepl", "help"),
            ("watn", "want"),
            ("opne", "open"),
            ("tehm", "them"),
            ("ocde", "code"),
            ("messagef", "message"),
            ("becausew", "because"),
            ("peoplek", "people"),
            ("languagef", "language"),
            ("keybod?", "keyboard?"),
            ("keybrd", "keyboard"),
            ("lke", "like"),
            ("hve", "have"),
            ("tey", "they"),
            ("tme", "time"),
            ("liek", "like"),
            ("thye", "they"),
            ("succinet", "succinct"),
            ("exmplae", "example"),
            ("exmplaes", "examples"),
            ("imagef", "image"),
            ("esaiyl", "easily"),
            ("poelpe", "people"),
            ("heandle", "handle"),
            ("il'll", "i'll"),
            ("im'm", "i'm"),
            ("iv've", "i've"),
            ("dont't", "don't"),
            ("wer're", "we're"),
            ("youl'll", "you'll"),
            ("succeded", "succeeded"),
            ("eys", "yes"),
            ("yse", "yes"),
            ("oen", "one"),
            ("egt", "get"),
            ("uor", "our"),
            ("wrk", "work"),
            ("bck", "back"),
            ("tke", "take"),
            ("evn", "even"),
            ("ony", "only"),
            ("wih", "with"),
            ("wht", "what"),
            ("whn", "when"),
            ("geting", "getting"),
            ("loking", "looking"),
            ("suport", "support"),
            ("posible", "possible"),
            ("sitll", "still"),
            ("abotu", "about"),
            ("whcih", "which"),
            ("woudl", "would"),
            ("fisrt", "first"),
            ("wolrd", "world"),
            ("disconnctes", "disconnects"),
            ("usernam,e", "username"),
            ("uisernmam,e", "username"),
            ("m,alfucntion", "malfunction"),
            ("exmpl,ae", "example"),
            ("thje", "the"),
            ("trhe", "the"),
            ("ansd", "and"),
            ("fotr", "for"),
            ("thse", "these"),
            ("deksotp", "desktop"),
            ("porbelm", "problem"),
            ("wroknig", "working"),
            ("tsetnig", "testing"),
            ("laso", "also"),
            ("tiem", "time"),
            ("wnat", "want"),
            ("nede", "need"),
            ("maed", "made"),
            ("software-factorty", "software-factory"),
            ("open-soruce", "open-source"),
            ("auto-swtich", "auto-switch"),
            ("sofwtare-factory", "software-factory"),
            ("cross-paltform", "cross-platform"),
            ("experiemmtn", "experiment"),
            ("sundso", "sounds"),
            ("wrkingo", "working"),
            ("tattention", "attention"),
            ("tattention.", "attention."),
            ("tisrelf", "itself"),
            ("tisrelf,", "itself,"),
            ("shuld", "should"),
            ("shold", "should"),
            ("relly", "really"),
            ("befoe", "before"),
            ("ireversisble", "irreversible"),
            ("ture", "true"),
            ("ture.", "true."),
            ("uri.valevski@gmial.com", "uri.valevski@gmail.com"),
            ("alice@gamil.com", "alice@gmail.com"),
            ("bob@gmail.con", "bob@gmail.com"),
            ("dev@hotmial.com", "dev@hotmail.com"),
            ("user@outlok.com", "user@outlook.com"),
            ("me@protonmial.com", "me@protonmail.com"),
        ]:
            res = self.det.suggest_minor_typo(string_to_keystrokes(typed, "us"), "us")
            self.assertIsNotNone(res, f"Expected typo fix for {typed!r} -> {expected!r}")
            self.assertEqual(res.to_text, expected)

        # Space-shift Tier 3: two unnatural lowercase abbreviations/artifacts ('ar ea' -> 'are a', etc.)
        for w1, w2, expected in [
            ("ar", "ea", "are a"),
            ("th", "ea", "the a"),
            ("toy", "ou", "to you"),
            ("ih", "ave", "i have"),
            ("wa", "snot", "was not"),
            ("t", "he", "the"),
            ("th", "e", "the"),
            ("t", "his", "this"),
            ("w", "ith", "with"),
            ("hav", "e", "have"),
            ("fro", "m", "from"),
            ("ont", "his", "on this"),
            ("ont", "he", "on the"),
            ("tot", "he", "to the"),
            ("oft", "he", "of the"),
            ("tot", "his", "to this"),
            ("oft", "his", "of this"),
            ("itt", "he", "it the"),
            ("itt", "his", "it this"),
            ("an", "dit", "and it"),
            ("t", "odo", "to do"),
            ("t", "obe", "to be"),
            ("h", "eis", "he is"),
            ("o", "nme", "on me"),
            ("c", "ontext", "context"),
            ("c", "omment", "comment"),
            ("p", "roblem", "problem"),
            ("d", "ocument", "document"),
            ("w", "orking", "working"),
        ]:
            res_ss = self.det.suggest_space_shift_typo(
                string_to_keystrokes(w1, "us"), string_to_keystrokes(w2, "us"), "us"
            )
            self.assertIsNotNone(res_ss, f"Expected space-shift fix for {w1!r} {w2!r}")
            self.assertEqual(res_ss.to_text, expected)
        for w1, w2 in [
            ("AR", "EA"), ("park", "ave"), ("inn", "ot"), ("ally", "ou"),
            ("f", "or"), ("h", "is"), ("h", "as"), ("w", "as"), ("c", "an"),
            ("on", "e"), ("no", "t"), ("you", "r"), ("a", "bout"), ("x", "or"), ("T", "he"),
            ("inf", "or"), ("fort", "he"), ("not", "his"), ("on", "his"), ("T", "odo"),
            ("x", "axis"), ("f", "string"), ("c", "style"), ("c", "lang"),
            ("p", "val"), ("m", "alloc"), ("g", "mail"), ("n", "ginx"), ("C", "ontext"),
        ]:
            self.assertIsNone(
                self.det.suggest_space_shift_typo(
                    string_to_keystrokes(w1, "us"), string_to_keystrokes(w2, "us"), "us"
                ),
                f"False positive space-shift on {w1!r} {w2!r}",
            )

        # Missing space before compound/medium-freq words ('havewebhook' -> 'have webhook')
        for typed, expected in [
            ("havewebhook", "have webhook"),
            ("thiswebhook", "this webhook"),
            ("haveautoswitch", "have autoswitch"),
            ("theopencode", "the opencode"),
            ("havetailscale", "have tailscale"),
            ("thispermission", "this permission"),
            ("seea", "see a"),
            ("havea", "have a"),
            ("makea", "make a"),
            ("froma", "from a"),
            ("ascene", "a scene"),
            ("abook", "a book"),
            ("afeature", "a feature"),
            ("aproblem", "a problem"),
            ("missedone", "missed one"),
            ("goodone", "good one"),
            ("niceone", "nice one"),
            ("newone", "new one"),
            ("fixedone", "fixed one"),
            ("triedone", "tried one"),
            ("bebable", "be able"),
            ("inbthe", "in the"),
            ("tobthe", "to the"),
            ("canbbe", "can be"),
            ("willbbe", "will be"),
        ]:
            res = self.det.suggest_missing_space_typo(string_to_keystrokes(typed, "us"), "us")
            self.assertIsNotNone(res, f"Expected missing-space split for {typed!r} -> {expected!r}")
            self.assertEqual(res.to_text, expected)

        # Safety: productive `'s` possessives, proper names, and 6-7 char tech/name identifiers stay untouched
        for safe in [
            "uri's", "hat's", "app's", "her's", "alice's", "claude's", "elad's", "uriva's",
            "shlomi's", "kushnir's", "bob's", "dan's", "cat's", "git's", "llm's", "gpt's",
            "lte's", "ti's", "eh's", "Btu's", "davi's", "itay's", "fromm's",
            "Sopmoe", "shlomi", "urivak", "kushni", "xorgcf", "libzst", "zlibng",
            "systemd", "wayland", "xserver", "kushnir", "shlomit", "cgroups", "vmlinuz",
            "deceasing", "notwithstanding", "therewithal", "whatsoever", "heretofore",
            "webhook", "autoswitch", "opencode",
            "mmio", "mmap", "sshd", "ttys", "uuid", "ggml", "gguf", "llvm", "ttft", "llms", "ddns",
            "deice", "wrier", "fromm", "thee", "yess", "nooo", "butt", "cann", "nott",
            "htop", "btop", "lsof", "fsck", "mkfs", "nvim", "tmux", "htmx", "trpc", "pnpm",
            "uwsgi", "glibc", "btrfs", "nmcli", "evdev", "dmesg", "lsblk", "lspci",
            "Myt", "MYT", "IFD", "awt", "bge", "bne", "odf", "tfo", "mne", "qat", "azt", "wriest",
            "zurich", "england", "alines", "ginat", "odr", "okr", "Mty", "MTY", "uman",
            "Seea", "oura", "alice@gmail.com", "user@example.com", "kreaken",
            "factotums", "highlanders", "higlihgte", "replensiihes",
            "misdealing", "conservation", "conversation",
            "so,me", "co,me", "we,ll", "a,ll", "al,so", "key,val", "x,y", "1,000",
            "Ascene", "async", "await", "coffined", "porpoised", "enconmis", "enconmiscs",
            "cadr", "copr", "imke", "enck", "lnk", "Jnot",
            "Opur", "hostlers", "infields", "reputing",
            "Fitler", "decnet", "arised", "wont", "dont", "cant", "cantt",
            "Whyu", "savvies", "usr/bin", "src/vemuies", "etc/hosts", "a/b", "w/o", "permfremrs/",
            "gooood", "woooow", "pleeease", "reeeally", "yessss", "yeeessss", "hmmmm",
            "blankest", "Mistrake", ":shru", ":smil", ":thumbsup", ":wq",
            "Ncie", "ptal", "guuy", "missedonec", "someone", "milestone", "timezone",
            "standalone", "CapitalOne", "MediaOne", "Missedone",
            "journald", "dockerd", "bluetoothd", "printf", "sprintf", "fprintf", "Messagef",
            "Keybod", "passwd", "stdout", "stderr", "youll", "ned",
            "epepaelaing", "juts", "weer", "evry", "Liek", "Thye", "Tey", "TME", "slummer",
            "inband", "canbus", "webable", "webonly", "outbox", "onboard", "forbid",
            "Shevat", "Indianan", "wth", "tht", "frm", "sababa", "shabbat", "bebop",
            "id'd", "ID'd", "bill's", "suer", "exampection", "tis", "Tis", "TIS", "Eys", "EYS",
            "WRK", "Wrk", "Ony", "ONY", "Thm", "THM", "Valey", "Sitll", "Balck", "sepak",
            "sueraneme", "Thje", "omne", "yoku", "bhut",
            "mask,img", "val,idx", "k,means", "m,step", "l,value", "yaml,toml",
            "Laso", "Tahn", "Nede", "Yera", "Tiem",
            "software-factory", "auto-scaler", "grid-cols", "flex-shrink", "bg-slate",
            "--factorty", "x-ray", "UTF-8", "react-dom", "node-gyp", "py-yaml",
            "SIGTTIN", "mcommerce", "Rieman", "issue0", "var0", "item0",
            "pap", "tst", "bne", "iu", "yt", "prpose", "neded", "campign", "provde", "trned",
            "omments", "poposed", "erform", "defned", "deined", "Shuld", "Relly",
            "Ture", "fisable",
        ]:
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe, "us"), "us"),
                f"False positive typo fix on {safe!r}",
            )
            self.assertIsNone(
                self.det.suggest_missing_space_typo(string_to_keystrokes(safe, "us"), "us"),
                f"False positive split on {safe!r}",
            )

        # Hebrew internal-sofit adjacent-key insertion ('מתקןם' -> 'מתקן', 'כןם' -> 'כן', 'איןם' -> 'אין', 'זיוןני' -> 'זיוני')
        for typed_he, expected_he in [
            ("מתקןם", "מתקן"),
            ("כמובןם", "כמובן"),
            ("זמןם", "זמן"),
            ("איןם", "אין"),
            ("כןם", "כן"),
            ("זיוןני", "זיוני"),
            ("בהלחה", "בהצלחה"),
            ("לפמים", "לפעמים"),
            ("שאנחו", "שאנחנו"),
            ("שבוות", "שבועות"),
            ("בפופריל", "בפרופיל"),
            ("פופריל", "פרופיל"),
            ("שכאיול", "שכאילו"),
            ("פעממיים", "פעמיים"),
        ]:
            res_he = self.det.suggest_minor_typo(string_to_keystrokes(typed_he, "il"), "il")
            self.assertIsNotNone(res_he, f"Expected Hebrew typo fix for {typed_he!r} -> {expected_he!r}")
            self.assertEqual(res_he.to_text, expected_he)
        for safe_he_omit in (
            "אומים", "המלחה", "פילות", "להאין", "להכיס", "שהכרזתי", "ושהמטרה", "לעדין",
            "מקוממות", "מקוררות", "ייאללה",
        ):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_he_omit, "il"), "il"),
                f"False positive Hebrew typo fix on {safe_he_omit!r}",
            )

        # US->IL quality guard: English typo + trailing apostrophe ('etcx'' -> 'קאבס,') must NOT
        # false-switch to obscure poor-LM Hebrew, while real Hebrew(+comma) & elongated words still switch,
        # and wrong-layout double-tap ('pgnnhho' -> 'פעממיים') fixes to 'פעמיים' (preserving 'ייאללה'/'סבבבה').
        self.assertIsNone(
            self.det.detect(string_to_keystrokes("etcx'", "us"), "us", ["us", "il"], context_words=0)
        )
        for hw in ("שלום,", "טוב,", "תודה,", "בסדר,", "אבל,", "כאילו,", "תמצמץ", "ווטסאפ"):
            dec_hw = self.det.detect(string_to_keystrokes(hw, "il"), "us", ["us", "il"], context_words=0)
            self.assertIsNotNone(dec_hw, f"Expected US->IL switch for {hw!r}")
            self.assertEqual(dec_hw.to_text, hw)
        dec_pg = self.det.detect(string_to_keystrokes("pgnnhho", "us"), "us", ["us", "il"], context_words=0)
        self.assertIsNotNone(dec_pg)
        self.assertEqual(dec_pg.to_text, "פעמיים")
        self.assertIsNotNone(dec_pg.replay_keys)
        dec_hh = self.det.detect(string_to_keystrokes("hhtkkv", "us"), "us", ["us", "il"], context_words=0)
        self.assertIsNotNone(dec_hh)
        self.assertEqual(dec_hh.to_text, "ייאללה")
        self.assertIsNone(dec_hh.replay_keys)

        # English context disambiguation for tst / bne / iu / neded / prpose + negative safety
        for prev_w, cur_w, exp_txt, exp_rep in [
            ("we'll", "tst.", "test.", False),
            ("should", "bne", "be", False),
            ("bne", "able", "be able", True),
            ("may", "iu", "i", False),
            ("iu", "think", "i think", True),
            ("if", "neded).", "needed).", False),
            ("as", "neded", "needed", False),
            ("can", "prpose", "propose", False),
            ("on", "prpose", "purpose", False),
        ]:
            res_c = self.det.suggest_context_typo(
                string_to_keystrokes(prev_w, "us"), string_to_keystrokes(cur_w, "us"), "us"
            )
            self.assertIsNotNone(res_c, f"Expected ctx fix for ({prev_w!r}, {cur_w!r})")
            self.assertEqual(res_c[0].to_text, exp_txt)
            self.assertEqual(res_c[1], exp_rep)
        for prev_s, cur_s in [
            ("the", "tst"), ("to", "tst"), ("we'll", "TST"), ("in", "tst"),
            ("to", "bne"), ("should", "BNE"), ("BNE", "able"), ("bne", "r0"),
            ("5000", "iu"), ("may", "IU"), ("does", "iu"), ("IU", "think"),
            ("it", "neded"), ("we", "neded"), ("they", "neded"),
            ("the", "pap?"), ("don't", "yt"), ("do", "yt"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_s, "us"), string_to_keystrokes(cur_s, "us"), "us"
                ),
                f"False positive ctx fix on ({prev_s!r}, {cur_s!r})",
            )

        # Wrong-layout + minor-typo back-correction for 6-char OOV Hebrew swap ('afthuk' -> 'שכאילו')
        bc_afthuk = self.det.back_correct_keys(string_to_keystrokes("afthuk", "us"), "us", "il")
        self.assertIsNotNone(bc_afthuk)
        self.assertEqual(render_keystrokes(bc_afthuk, "il"), "שכאילו")

        # Known sites / modern dev tools typed in Hebrew layout ('טמקא' -> 'ynet' at ctx=0 only,
        # protecting mid-sentence Hebrew 'טמקא'; OOV modern tools 'בישאעפא' -> 'chatgpt', etc.)
        dec_ynet0 = self.det.detect(string_to_keystrokes("טמקא", "il"), "il", ["us", "il"], context_words=0)
        self.assertIsNotNone(dec_ynet0)
        self.assertEqual(dec_ynet0.to_text, "ynet")
        self.assertIsNone(
            self.det.detect(string_to_keystrokes("טמקא", "il"), "il", ["us", "il"], context_words=1)
        )
        for tool in ("chatgpt", "kubectl", "pytest", "pnpm", "tmux"):
            dec_tool = self.det.detect(string_to_keystrokes(tool, "us"), "il", ["us", "il"], context_words=0)
            self.assertIsNotNone(dec_tool, f"Expected Hebrew-typed {tool!r} to switch to 'us'")
            self.assertEqual(dec_tool.to_text, tool)

        # Hebrew lookbehind context disambiguation ('אני ראוה' -> 'אני רואה', 'את אוצה' -> 'את רוצה';
        # keeps 'חלון ראוה' and 'הזמן אוצה' untouched) and deep prefix check for idle final-swap safety.
        res_ctx_he = self.det.suggest_context_typo(
            string_to_keystrokes("אני", "il"), string_to_keystrokes("ראוה", "il"), "il"
        )
        self.assertIsNotNone(res_ctx_he)
        self.assertEqual(res_ctx_he[0].to_text, "רואה")
        self.assertFalse(res_ctx_he[1])
        self.assertIsNone(
            self.det.suggest_context_typo(
                string_to_keystrokes("חלון", "il"), string_to_keystrokes("ראוה", "il"), "il"
            )
        )
        for prev_he in ("את", "אתה", "אני", "לא", "מה"):
            res_otza = self.det.suggest_context_typo(
                string_to_keystrokes(prev_he, "il"), string_to_keystrokes("אוצה", "il"), "il"
            )
            self.assertIsNotNone(res_otza, f"Expected '{prev_he} אוצה' -> 'רוצה'")
            self.assertEqual(res_otza[0].to_text, "רוצה")
            self.assertFalse(res_otza[1])
        self.assertIsNone(
            self.det.suggest_context_typo(
                string_to_keystrokes("הזמן", "il"), string_to_keystrokes("אוצה", "il"), "il"
            )
        )
        # Context-disambiguated lowercase 'tis' -> 'this' after prepositions/verbs ('in tis' -> 'this'),
        # while protecting capitalized 'TIS'/'Tis' and poetic "'tis" contexts.
        for prev_tis in ("in", "on", "for", "with", "fix", "use", "is"):
            res_tis = self.det.suggest_context_typo(
                string_to_keystrokes(prev_tis, "us"), string_to_keystrokes("tis", "us"), "us"
            )
            self.assertIsNotNone(res_tis, f"Expected '{prev_tis} tis' -> 'this'")
            self.assertEqual(res_tis[0].to_text, "this")
            self.assertFalse(res_tis[1])
        for prev_safe, cur_safe in (("in", "TIS"), ("in", "Tis"), ("well", "tis")):
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_safe, "us"), string_to_keystrokes(cur_safe, "us"), "us"
                ),
                f"False positive context typo on {prev_safe!r} {cur_safe!r}",
            )
        # Strictly singular determiner + rolled-over possessive 'Xs'' -> "X's"
        # (protects complementizer 'that' + plural possessive and singular -s nouns).
        for prev_poss, cur_poss, exp_poss in (
            ("this", "accounts'", "account's"),
            ("a", "friends'", "friend's"),
            ("an", "accounts'", "account's"),
            ("each", "users'", "user's"),
            ("every", "customers'", "customer's"),
            ("one", "teams'", "team's"),
            ("another", "phones'", "phone's"),
        ):
            res_poss = self.det.suggest_context_typo(
                string_to_keystrokes(prev_poss, "us"), string_to_keystrokes(cur_poss, "us"), "us"
            )
            self.assertIsNotNone(res_poss, f"Expected '{prev_poss} {cur_poss}' -> {exp_poss!r}")
            self.assertEqual(res_poss[0].to_text, exp_poss)
            self.assertFalse(res_poss[1])
        for prev_safe, cur_safe in (
            ("that", "accounts'"),
            ("that", "users'"),
            ("the", "accounts'"),
            ("a", "boss'"),
            ("this", "status'"),
            ("this", "news'"),
            ("a", "class'"),
            ("a", "lens'"),
            ("this", "virus'"),
            ("this", "'accounts'"),
        ):
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_safe, "us"), string_to_keystrokes(cur_safe, "us"), "us"
                ),
                f"False positive singular possessive fix on {prev_safe!r} {cur_safe!r}",
            )
        self.assertFalse(self.det.is_deep_prefix(string_to_keystrokes("רוהצ", "il"), "il"))
        for deep_pre, lay in [("מיינ", "il"), ("האתמ", "il"), ("לדרב", "il"), ("shti", "us"), ("veyr", "us")]:
            self.assertTrue(
                self.det.is_deep_prefix(string_to_keystrokes(deep_pre, lay), lay),
                f"Expected is_deep_prefix=True for {deep_pre!r} [{lay}]",
            )

        # Context typo 'si this' -> 'is this' and 'you se' / 'se if' -> 'see',
        # while keeping 'SI units', 'si units', 'us this', 'iPhone SE', 'se portland' untouched
        res_si = self.det.suggest_context_typo(
            string_to_keystrokes("si", "us"), string_to_keystrokes("this", "us"), "us"
        )
        self.assertIsNotNone(res_si)
        self.assertEqual(res_si[0].to_text, "is this")
        self.assertTrue(res_si[1])
        for w1_se, w2_se, exp_se, exp_prev_se in [
            ("you", "se", "see", False),
            ("i", "se", "see", False),
            ("can't", "se", "see", False),
            ("se", "if", "see if", True),
            ("se", "fit.", "see fit.", True),
            ("se", "what", "see what", True),
        ]:
            res_se = self.det.suggest_context_typo(
                string_to_keystrokes(w1_se, "us"), string_to_keystrokes(w2_se, "us"), "us"
            )
            self.assertIsNotNone(res_se, f"Expected context fix for {w1_se!r} {w2_se!r}")
            self.assertEqual(res_se[0].to_text, exp_se)
            self.assertEqual(res_se[1], exp_prev_se)
        for w1_safe, w2_safe in [
            ("SI", "this"), ("si", "units"), ("si", "es"), ("us", "this"),
            ("iphone", "SE"), ("iphone", "se"), ("you", "SE"), ("SE", "if"), ("se", "portland"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(w1_safe, "us"), string_to_keystrokes(w2_safe, "us"), "us"
                ),
                f"False positive context fix on {w1_safe!r} {w2_safe!r}",
            )

        # Enter-graze trailing apostrophe ('using'<Enter> -> 'using') while keeping quotes & possessives safe
        res_eg = self.det.suggest_minor_typo(
            string_to_keystrokes("using'", "us"), "us", open_single_quote=False, enter_graze_apos=True
        )
        self.assertIsNotNone(res_eg)
        self.assertEqual(res_eg.to_text, "using")
        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("using'", "us"), "us", open_single_quote=True, enter_graze_apos=True
            )
        )
        self.assertIsNone(
            self.det.suggest_minor_typo(
                string_to_keystrokes("using'", "us"), "us", open_single_quote=False, enter_graze_apos=False
            )
        )
        for safe_eg in ("users'", "doin'", "'using'"):
            self.assertIsNone(
                self.det.suggest_minor_typo(
                    string_to_keystrokes(safe_eg, "us"), "us", open_single_quote=False, enter_graze_apos=True
                )
            )

        # Hebrew 'במאת' -> 'באמת' on clause-end (Enter or punctuation) & non-complement lookahead,
        # while keeping construct phrases ('במאת האחוזים', 'במאת השנים', 'במאת אלף', 'במאת ה-20') untouched,
        # plus deep-internal Hebrew adjacent-key fat-finger ('תכעסבי' -> 'תכעסי', protecting 'כבמקרה'/'ככלבלב')
        res_tk = self.det.suggest_minor_typo(string_to_keystrokes("תכעסבי", "il"), "il")
        self.assertIsNotNone(res_tk)
        self.assertEqual(res_tk.to_text, "תכעסי")
        for safe_he_ins in ("כבמקרה", "ככלבלב", "הוטרגת", "שיאכפת", "מדגיעים"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_he_ins, "il"), "il"),
                f"False positive on {safe_he_ins!r}",
            )
        self.assertIsNone(
            self.det.suggest_minor_typo(string_to_keystrokes("במאת", "il"), "il", clause_end=False)
        )
        res_bm_ent = self.det.suggest_minor_typo(string_to_keystrokes("במאת", "il"), "il", clause_end=True)
        self.assertIsNotNone(res_bm_ent)
        self.assertEqual(res_bm_ent.to_text, "באמת")
        for s_bm, exp_bm in [("במאת.", "באמת."), ("במאת,", "באמת,"), ("במאת?", "באמת?"), ("במאת!", "באמת!")]:
            res_bmp = self.det.suggest_minor_typo(string_to_keystrokes(s_bm, "il"), "il")
            self.assertIsNotNone(res_bmp, f"Expected clause-end fix for {s_bm!r}")
            self.assertEqual(res_bmp.to_text, exp_bm)
        for next_fix in ("לא", "אני", "שזה", "כן", "אין", "צריך", "חושב"):
            res_bmc = self.det.suggest_context_typo(
                string_to_keystrokes("במאת", "il"), string_to_keystrokes(next_fix, "il"), "il"
            )
            self.assertIsNotNone(res_bmc, f"Expected lookahead fix for 'במאת {next_fix}'")
            self.assertEqual(res_bmc[0].to_text, f"באמת {next_fix}")
            self.assertTrue(res_bmc[1])
        for next_safe in ("האחוזים", "אחוזים", "אחוז", "השנים", "אלף", "מיליון", "שקל", "שקלים", "המאה", "ה-20"):
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes("במאת", "il"), string_to_keystrokes(next_safe, "il"), "il"
                ),
                f"False positive on 'במאת {next_safe}'",
            )

        # Elongated / expressively stretched wrong-layout words ('xcccv' -> 'סבבבה', 'טקדדדד' -> 'yessss')
        for cur_lay, tgt_lay, typed_word, expected_word in [
            ("us", "il", "xcccv", "סבבבה"),
            ("us", "il", "xccccv", "סבבבבה"),
            ("us", "il", "yuccc", "טובבב"),
            ("us", "il", "akuooo", "שלוםםם"),
            ("us", "il", "hhtkkv", "ייאללה"),
            ("us", "il", "qabhv", "/שניה"),
            ("il", "us", "טקדדדד", "yessss"),
            ("il", "us", "יקךךםםם", "hellooo"),
            ("il", "us", "פךקשששדק", "pleaaase"),
        ]:
            dec_el = self.det.detect(string_to_keystrokes(typed_word, cur_lay), cur_lay, ["us", "il"], context_words=1)
            self.assertIsNotNone(dec_el, f"Expected elongated switch for {typed_word!r} -> {expected_word!r}")
            self.assertEqual(dec_el.to_layout, tgt_lay)
            self.assertEqual(dec_el.to_text, expected_word)
        for safe_el in ["yessss", "noooo", "hellooo", "xxx", "zzz", "errcode", "llvmlib", "ccache", "soooo", "qptr", "qwen", "qwik", "qemu"]:
            self.assertIsNone(
                self.det.detect(string_to_keystrokes(safe_el, "us"), "us", ["us", "il"]),
                f"False positive elongated switch on {safe_el!r}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
