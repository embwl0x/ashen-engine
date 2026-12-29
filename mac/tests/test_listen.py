"""Small checks for a note's journey. All mailboxes are private to the check."""
from io import StringIO
import json
import os
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from studio import listen, who
with patch("studio.native.arrays", return_value=(None, None, lambda: None)):
    from studio import agent, film, live, update


class Notes(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.live = self.root/"takes/.live"
        for module in (live, who): self.enterContext(patch.object(module, "FOLDER", self.live))
        for module in (film, update): self.enterContext(patch.object(module, "ROOT", self.root))
        self.enterContext(patch.object(who, "HERE", None))
        self.enterContext(patch.object(listen, "SAID", self.live/"said"))
        self.enterContext(patch.object(listen, "checkouts", return_value=([listen.ROOT], [])))
        self.enterContext(patch.object(listen, "understood", lambda notes, **kw: [n for n, _ in notes]))
        self.enterContext(patch.dict(os.environ, CODEX_THREAD_ID="one", CLAUDE_CODE_SESSION_ID="", ASHEN_AS="", ASHEN_NOTES=""))
        self.one = who.current()
        self.box = self.live/"for"/self.one[0]["id"]
        self.file = self.box/"1.json"
        self.box.mkdir(parents=True)
        listen.SAID.mkdir()
        self.file.write_text('{"says":"here"}')
        self.addCleanup(listen.unsaid)

    def test_old_mailbox_and_two_sessions(self):
        self.assertFalse(list(listen.SAID.glob("*.json")))
        (listen.SAID/"2.json").write_text('{"to":[0.2,0.4]}')
        os.environ["CODEX_THREAD_ID"] = "two"
        who.seen()
        self.assertEqual(listen.heard(), [{"to": [.2,.4]}])
        listen.given()
        self.assertTrue(self.file.exists())
        who.HERE = self.one
        with patch.object(listen, "checkouts", side_effect=AssertionError):
            self.assertEqual(listen.heard(), [{"says": "here"}])
        listen.given()
        self.assertFalse(listen.waiting())

    def test_nested(self):
        os.environ["CLAUDE_CODE_SESSION_ID"] = "outer"
        with patch.object(os, "getppid", return_value=5), patch.object(who, "process", side_effect=[(4,"codex",1),(1,"claude",2)]):
            who.seen()
        self.assertTrue(who.HERE[0]["outer"])
        self.assertFalse(listen.heard())
        other = listen.boxes(True)[1]
        other.mkdir(exist_ok=True)
        (other/"2.json").write_text('{"says":"also"}')
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, [])
        self.addCleanup(signal.pthread_sigmask, signal.SIG_SETMASK, mask)
        self.assertEqual([n["says"] for n, _ in listen.wait(0)], ["here","also"])

    def test_dead_claimer_and_hand_on(self):
        self.file.rename(self.file.with_suffix(".2147483647"))
        self.assertTrue(listen.heard())
        listen.unsaid()
        due = listen.waiting()
        os.environ["CODEX_THREAD_ID"] = "two"
        who.seen()
        new = listen.boxes()[1]/self.file.name
        new.parent.mkdir()
        self.file.rename(new)
        self.assertFalse(listen.take(due))
        self.assertEqual(listen.heard(), [{"says":"here"}])

    def test_cached_guide(self):
        self.assertIn("person_watching", agent.run("guide", {"ask":"HAND"}))
        listen.given()
        again = agent.run("guide", {"ask":"HAND"})
        self.assertNotIn("person_watching", again)
        self.assertNotIn("listen", again)

    def test_labels_and_presence(self):
        self.assertEqual(self.one[0]["name"], "Codex")
        (self.root/".git").touch()
        self.assertEqual(who.identity()[0]["name"], "Codex · "+self.root.name)
        old, = (self.live/"around").iterdir()
        stamp = old.stat().st_mtime_ns
        with who.listening("Ivy"):
            self.assertTrue((self.live/"listening"/str(os.getpid())).exists())
        who.seen()
        self.assertEqual(who.HERE[0]["alias"], "Ivy")
        self.assertEqual(old.stat().st_mtime_ns, stamp)
        self.assertFalse(list((self.live/"listening").iterdir()))
        self.assertNotIn('"one"', old.read_text())

    def test_process_and_mcp(self):
        del os.environ["CODEX_THREAD_ID"]
        with patch.object(os, "getppid", return_value=5), patch.object(who, "process", side_effect=[(4,"zsh",1),(1,"Brush",2)]):
            who.seen()
        self.assertEqual(who.HERE[0]["pid"], 4)
        self.assertEqual(listen.boxes(), [listen.SAID])
        hello = b'{"jsonrpc":"2.0","method":"initialize","id":1,"params":{"clientInfo":{"name":"Canvas"}}}\n'
        with patch.object(os, "read", side_effect=[hello, b""]), patch("sys.stdout", new_callable=StringIO):
            self.assertIsNone(agent.serve())
        self.assertEqual(who.HERE[0]["name"], "Canvas")
        self.assertEqual(who.HERE[0]["pid"], os.getpid())
        self.assertFalse(listen.heard())
        own = listen.boxes()[1]
        own.mkdir()
        self.file.rename(own/self.file.name)
        self.assertEqual(listen.heard(), [{"says":"here"}])

    def test_live_piece_and_past(self):
        with live.Live(doing="piece", folder=str(self.root)) as drawing:
            self.assertEqual(json.loads(drawing.file.read_text())["who"], self.one)
            self.assertFalse((self.live/"made").exists())
        fresh = self.root/"look"
        fresh.touch()
        saved = live.remember(fresh, "Look")
        self.assertTrue((self.live/"made"/who.digest(str(saved))).exists())

    def test_publish(self):
        (self.root/"pieces").mkdir()
        draft, final = self.root/"look.jpg", self.root/"final.mp4"
        plan = SimpleNamespace(folder=self.root, roles={draft:"look", final:"final"})
        for output in (draft, final):
            fresh = self.root/"new"
            fresh.write_bytes(b"new")
            plan.sources = SimpleNamespace(stable=lambda: False)
            self.assertIsNone(film.publish(plan, {output:fresh}))
            self.assertFalse((self.live/"made"/who.digest(str(output))).exists())
            plan.sources = SimpleNamespace(stable=lambda: True)
            film.publish(plan, {output:fresh})
            os.environ["CODEX_THREAD_ID"] = "two"
            who.seen()
        records = (json.loads(f.read_text()) for f in (self.live/"made").iterdir())
        made = {Path(d["path"]): d["who"] for d in records}
        self.assertEqual(made, {draft:self.one, final:who.HERE})
        draft.unlink()
        with film.watch_folder(final, []) as folder: pass
        self.assertFalse((self.live/"made"/who.digest(str(draft))).exists())
        self.assertTrue((self.live/"made"/who.digest(str(folder))).exists())

    def test_failed_write(self):
        with self.assertRaises(TypeError): who.write(self.box/"new", object())
        self.assertEqual(list(self.box.iterdir()), [self.file])


if __name__ == "__main__":
    unittest.main()
