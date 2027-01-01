"""tools/start_settings.py: the settings file start-basalt.bat makes for a model, and what it leaves alone."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.config import build_parser, model_settings, read_config  # noqa: E402
from tools import start_settings as S  # noqa: E402

VALUES = {"max-context": 131072, "kv": "int8", "vision": "dynamic", "conversation-cache-disk-mib": 30720}


class StartSettings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.top = Path(tmp.name).resolve()
        self.root = self.top / "basalt"
        self.model = self.root / "models" / "Some Model" / "Some Model-IQ3.basalt"
        self.model.parent.mkdir(parents=True)
        self.model.touch()
        self.file = self.root / "settings" / "Some_Model-IQ3.json"
        for name, value in (("ROOT", self.root), ("FOLDER", self.root / "settings"), ("settings", lambda path: dict(VALUES))):
            p = mock.patch.object(S, name, value)
            p.start()
            self.addCleanup(p.stop)

    def words(self, *given, model=None):
        self.said = io.StringIO()
        with contextlib.redirect_stderr(self.said):
            return S.words(str(model or self.model), list(given))

    def test_first_start_makes_a_file_the_server_takes(self):
        self.assertEqual(self.words("--port", "8081"), f'--config "{self.file.relative_to(self.root)}"')
        entry = read_config(str(self.file))["models"][0]
        self.assertEqual(entry, {"model": "../models/Some Model/Some Model-IQ3.basalt", **VALUES})
        (a, *_), = model_settings(build_parser(), ["--config", str(self.file)])
        self.assertEqual((Path(a.model).resolve(), a.port, a.vision), (self.model, 8080, "dynamic"))
        for key, says in S.SAYS.items():
            self.assertRegex(self.file.read_text(encoding="utf-8"), f'"{key}": .*// {says[:20]}')

    def test_a_model_elsewhere_is_named_in_full(self):
        other = self.top / "Mod\u00e8les" / "x.basalt"
        other.parent.mkdir()
        other.touch()
        self.words(model=other)
        self.assertEqual(read_config(str(self.root / "settings" / "x.json"))["models"][0]["model"], other.as_posix())

    def test_the_owner_s_changes_stay(self):
        self.words()
        mine = self.file.read_bytes().replace(b"131072", b"65536").replace(b"8080 ", b"9000 ") + b"// mine\r\n"
        self.file.write_bytes(mine)
        self.words()
        self.assertEqual(self.file.read_bytes(), mine)

    def test_the_page_opens_unless_the_file_says_no(self):
        self.assertNotIn("--open", self.words())
        (a, *_), = model_settings(build_parser(), ["--config", str(self.file)])
        self.assertIs(a.open, True)
        self.assertIs(a.update_notice, True)
        text = self.file.read_text(encoding="utf-8")
        self.file.write_text(text.replace('"open": true', '"open": false'), encoding="utf-8")
        self.assertNotIn("--open", self.words())
        self.file.write_text("".join(line for line in text.replace("8080, ", "8080  ").splitlines(True) if '"open"' not in line and '"update-notice"' not in line), encoding="utf-8")
        self.assertTrue(self.words().endswith('.json" --open --update-notice'), "a file from before there were these two")

    def test_no_word_of_a_newer_version_where_the_file_says_no(self):
        self.words()
        text = self.file.read_text(encoding="utf-8")
        self.file.write_text(text.replace('"update-notice": true ', '"update-notice": false'), encoding="utf-8")
        self.assertNotIn("--update-notice", self.words())
        (a, *_), = model_settings(build_parser(), ["--config", str(self.file)])
        self.assertIs(a.update_notice, False)
        # a file of 4090.5 says "open" and nothing of this one
        self.file.write_text("".join(line for line in text.replace('"open": true, ', '"open": true  ').splitlines(True) if '"update-notice"' not in line), encoding="utf-8")
        self.assertTrue(self.words().endswith('.json" --update-notice'))

    def test_chats_are_saved_unless_the_file_says_no(self):
        self.assertNotIn("conversation-cache", self.words())
        text = self.file.read_text(encoding="utf-8")
        self.file.write_text(text.replace("30720", "0    "), encoding="utf-8")
        self.assertNotIn("conversation-cache", self.words())
        # a file of 4090.5 says nothing of it
        older = "".join(line for line in text.replace('"dynamic", ', '"dynamic"  ').splitlines(True) if "conversation-cache" not in line)
        self.file.write_text(older, encoding="utf-8")
        words = self.words()
        self.assertTrue(words.endswith('.json" --conversation-cache-disk-mib 30720'), words)
        # the menu's answer comes with the given flags and is the only word on it
        self.assertNotIn("conversation-cache", self.words("--conversation-cache-disk-mib", "0"))
        # the flag reaches the engine beside the file, as if the file said it
        ((_, engine_words, *_),) = model_settings(build_parser(), ["--config", str(self.file), "--conversation-cache-disk-mib", "30720"])
        self.assertEqual(engine_words[engine_words.index("--conversation-cache-disk-mib") + 1], "30720")

    def test_a_moved_model_changes_its_path_alone(self):
        self.words()
        before = self.file.read_text(encoding="utf-8").replace("131072", "65536")
        self.file.write_text(before, encoding="utf-8")
        moved = self.top / self.model.name
        self.model.rename(moved)
        self.words(model=moved)
        self.assertEqual(self.file.read_text(encoding="utf-8"),
                         before.replace("../models/Some Model/Some Model-IQ3.basalt", moved.as_posix()))

    def test_a_file_that_names_another_model_is_the_owner_s_choice(self):
        self.words()
        (self.model.parent / "other.basalt").touch()
        self.file.write_text(self.file.read_text(encoding="utf-8").replace("Some Model-IQ3.basalt", "other.basalt"), encoding="utf-8")
        mine = self.file.read_bytes()
        self.words()
        self.assertEqual(self.file.read_bytes(), mine)

    def test_a_broken_file_is_left_for_the_server_to_name(self):
        self.words()
        self.file.write_text('{ "version": 2, "models": [ }', encoding="utf-8")
        self.assertIn("--config", self.words())
        self.assertEqual(self.file.read_text(encoding="utf-8"), '{ "version": 2, "models": [ }')

    def test_flags_where_there_can_be_no_file(self):
        flags = "--max-context 131072 --kv int8 --vision dynamic --conversation-cache-disk-mib 30720 --open --update-notice"
        self.assertEqual(self.words("--alias", "me"), flags)
        self.assertEqual(self.words("--alias=me"), flags)
        self.assertFalse(self.file.exists())
        with mock.patch.object(Path, "mkdir", side_effect=PermissionError(13, "Permission denied")):
            self.assertEqual(self.words(), flags)
        self.assertIn("Permission denied", self.said.getvalue())


class Choose(unittest.TestCase):
    """The menu: models in models/, else in the folder named last time, else the user is asked; then how to start the model."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.top = Path(tmp.name).resolve()
        self.root, self.far = self.top / "basalt", self.top / "My Mod\u00e8les"
        (self.root / "models").mkdir(parents=True)
        self.names = {"z-flash": "Qwen3.8-Flash-Next GSQ-RCO", "b-glimmer": "Muse Glimmer 1.5 30B NVFP4", "a-other": "Another Model"}
        file = mock.Mock(side_effect=lambda path: mock.Mock(read=lambda _: S.json.dumps(
            {"gguf_kv": {"general.name": self.names[Path(path).stem]}}).encode()))
        for name, value in (("ROOT", self.root), ("FOLDER", self.root / "settings"), ("ModelFile", file),
                            ("settings", lambda path: {k: v for k, v in VALUES.items() if k != S.SAVED or "flash" in path}), ("vector", lambda path: "v.gguf" if "flash" in path else "")):
            p = mock.patch.object(S, name, value)
            p.start()
            self.addCleanup(p.stop)

    def models(self, folder, *stems):
        for stem in stems:
            (folder / stem).mkdir(parents=True, exist_ok=True)
            (folder / stem / f"{stem}.basalt").touch()

    def choose(self, *lines):
        self.said = io.StringIO()
        with contextlib.redirect_stderr(self.said), mock.patch.object(S.sys, "stdin", io.StringIO("".join(f"{x}\n" for x in lines))):
            return S.choose()

    def test_the_menu_s_order_and_the_questions_after_it(self):
        self.models(self.root / "models", *self.names)
        self.assertEqual([t.split("  ")[0] for _, t, _ in S.choices(self.root / "models")],
                         ["Another Model", "Muse Glimmer 1.5", "Qwen3.8-Flash-Next"])
        at = str(self.root / "models" / "z-flash" / "z-flash.basalt")
        self.assertEqual(self.choose("3", "", ""), (at, "30720", ""))
        self.assertEqual(self.choose("9", "x", "3", "7", "2", "2"), (at, "0", "v.gguf"))
        self.assertIn("normal or abliterated", self.said.getvalue())
        self.assertEqual(self.choose("3", "b", "3", "2", "b", "3", "1", "1"), (at, "30720", ""))
        for lines in (("q",), ("3", "q"), ("3", "1", "q"), ("3",), ("3", "1")):
            self.assertIsNone(self.choose(*lines))
        self.assertEqual(self.choose("")[1:], ("-", ""), "a model that saves no chats is not asked about them")

    def test_enter_follows_the_settings_file(self):
        self.models(self.root / "models", "z-flash")
        (self.root / "settings").mkdir()
        (self.root / "settings" / "z-flash.json").write_text(
            '{"version": 2, "models": [{"model": "z-flash.basalt", "conversation-cache-disk-mib": 0}]}', encoding="utf-8")
        self.assertEqual(self.choose("1", "1", "")[1], "0")
        self.assertEqual(self.choose("1", "1", "1")[1], "30720")

    def test_the_user_is_asked_once_for_the_folder(self):
        self.models(self.far, "b-glimmer")
        at = (str(self.far / "b-glimmer" / "b-glimmer.basalt"), "-", "")
        self.assertEqual(self.choose(str(self.top / "nowhere"), str(self.root), f'"{self.far}"', "1"), at)
        self.assertIn("There is no folder", self.said.getvalue())
        self.assertIn("There is no .basalt file in", self.said.getvalue())
        self.assertEqual(self.choose("1"), at)
        self.assertNotIn("Folder:", self.said.getvalue())
        self.assertIsNone(self.choose("f", ""))

    def test_no_answer_and_an_unfinished_download_start_nothing(self):
        self.assertIsNone(self.choose())
        self.models(self.root / "models", "b-glimmer")
        (self.root / "models" / "b-glimmer" / "b-glimmer.basalt.aria2").touch()
        self.assertIsNone(self.choose("1", "q"))
        self.assertIn("not finished", self.said.getvalue())


if __name__ == "__main__":
    unittest.main()
