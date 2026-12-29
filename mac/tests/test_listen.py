"""Small checks for a note's journey. All mailboxes are private to the check."""
import json
from io import StringIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from studio import listen, who


class Notes(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.live = Path(folder)/"takes/.live"
        self.enterContext(patch.object(who, "FOLDER", self.live))
        self.enterContext(patch.object(who, "HERE", None))
        self.enterContext(patch.object(listen, "SAID", self.live/"said"))
        self.enterContext(patch.object(listen, "checkouts", return_value=([listen.ROOT], [])))
        self.enterContext(patch.dict(os.environ, CODEX_THREAD_ID="one", CLAUDE_CODE_SESSION_ID="", ASHEN_AS="", ASHEN_NOTES=""))
        self.file = listen.SAID/"1.json"
        self.file.parent.mkdir(parents=True)
        self.one = who.identity()
        os.environ["CODEX_THREAD_ID"] = "two"
        self.two = who.identity()
        self.addCleanup(listen.unsaid)

    def leave(self, maker=None):
        note = {"says": "here"}
        if maker: note.update({"for": maker["ids"], "to": maker["name"]})
        self.file.write_text(json.dumps(note))

    def test_two_chats_and_an_answer(self):
        self.leave(self.one)
        who.HERE = self.two
        self.assertFalse(listen.heard())
        self.assertTrue(self.file.exists())
        who.HERE = self.one
        with patch.object(listen, "understood", side_effect=lambda notes, **kw: [n for n, _ in notes]):
            self.assertEqual(listen.heard(), [{"says": "here"}])
        self.assertFalse(listen.take([self.file]))
        listen.given()
        self.assertFalse(listen.waiting())

    def test_nested(self):
        os.environ["CLAUDE_CODE_SESSION_ID"] = "outer"
        both = who.identity()
        del os.environ["CODEX_THREAD_ID"]
        for who.HERE in (who.identity(), self.two):
            self.leave(both)
            self.assertTrue(listen.take([self.file]))
            listen.given()

    def test_only_addressed_notes_ride_back_from_another_checkout(self):
        who.HERE = self.one
        self.leave()
        self.assertFalse(listen.take([self.file], addressed=True))
        self.leave(self.one)
        self.assertTrue(listen.take([self.file], addressed=True))

    def test_unknown_maker_and_old_note(self):
        who.HERE = self.two
        self.leave()
        self.assertTrue(listen.take([self.file]))
        listen.given()
        self.file.write_text('{"to":[0.2,0.4]}')
        self.assertEqual(listen.take([self.file])[0][0]["to"], [.2,.4])

    def test_killed_before_print(self):
        self.leave(self.one)
        mine = self.file.with_suffix(".2147483647")
        self.file.rename(mine)
        who.HERE = self.two
        self.assertFalse(listen.take(listen.waiting()))
        who.HERE = self.one
        self.assertTrue(listen.take(listen.waiting()))
        listen.given()
        self.assertFalse(listen.waiting())

    def test_release_during_claim_and_then_to_anyone(self):
        who.HERE = self.one
        self.leave(self.one)
        def hand(file, addressed):
            self.leave(self.two)
            return True
        with patch.object(listen, "offered", hand):
            self.assertFalse(listen.take([self.file]))
        self.assertTrue(self.file.exists())
        who.HERE = self.two
        self.assertTrue(listen.take([self.file]))
        listen.unsaid()
        self.leave()
        who.HERE = self.one
        self.assertTrue(listen.take([self.file]))

    def test_identity_and_presence(self):
        os.environ["CODEX_THREAD_ID"] = "private-session"
        os.environ["ASHEN_AS"] = "me@example.com"
        with who.listening("Ivy"):
            self.assertEqual(who.HERE["name"], "Ivy")
            self.assertTrue((self.live/"listening"/str(os.getpid())).exists())
            who.made(self.live/"a")
        self.assertFalse(list((self.live/"listening").iterdir()))
        old, = (self.live/"around").iterdir()
        os.utime(old, (1, 1))
        dead = self.live/"listening/2147483647"
        dead.write_text("{}")
        who.HERE = self.two
        who.seen()
        self.assertFalse(dead.exists())
        self.assertFalse(old.exists())
        who.made(self.live/"a")
        with patch.dict(os.environ, ASHEN_NOTES="leave"):
            who.HERE = self.one
            who.made(self.live/"a")
        record, = (self.live/"made").iterdir()
        self.assertEqual(json.loads(record.read_text()), self.two)
        for file in self.live.rglob("*"):
            if file.is_file():
                self.assertNotIn("private-session", file.read_text())
                self.assertNotIn("@", file.read_text())

    def test_process_birth_and_mcp(self):
        del os.environ["CODEX_THREAD_ID"]
        def chain(pid):
            return {5: (4, "zsh", 10), 4: (3, "Python", 11), 3: (1, "Brush", 12)}[pid]
        with patch.object(os, "getppid", return_value=5), patch.object(who, "process", side_effect=chain):
            first = who.identity()
            self.assertEqual(first["pid"], 3)
        with patch.object(os, "getppid", return_value=3), patch.object(who, "process", return_value=(1, "Brush", 13)):
            self.assertNotEqual(who.identity()["ids"], first["ids"])
        self.assertTrue(who.identity(client="Canvas")["name"].startswith("Canvas"))
        self.assertEqual(who.identity(client="Canvas")["pid"], os.getpid())

    def test_live_picture_from_an_mcp_client(self):
        with patch("studio.native.arrays", return_value=(None, None, lambda: None)):
            from studio import agent, live, update
        self.enterContext(patch.object(live, "FOLDER", self.live))
        self.enterContext(patch.object(update, "ROOT", self.live.parents[1]))
        hello = b'{"jsonrpc":"2.0","method":"initialize","id":1,"params":{"clientInfo":{"name":"Canvas"}}}\n'
        with patch.object(os, "read", side_effect=[hello, b""]), patch("sys.stdout", new_callable=StringIO):
            self.assertIsNone(agent.serve())
        self.assertTrue(who.HERE["name"].startswith("Canvas"))
        self.assertTrue(set(who.HERE["ids"]).isdisjoint(self.two["ids"]))
        with live.Live(doing="board", folder=str(self.live.parent/"shot-test")) as drawing:
            self.assertEqual(json.loads(drawing.file.read_text())["who"], who.HERE)
        self.assertFalse(drawing.file.exists())
        self.assertEqual(json.loads(next((self.live/"made").iterdir()).read_text()), who.HERE)


if __name__ == "__main__":
    unittest.main()
