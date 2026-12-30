"""Small checks for a note's journey. All mailboxes are private to the check."""
from io import StringIO
import json
import os
from pathlib import Path
import random
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from studio import listen, who
with patch("studio.native.arrays", return_value=(None, None, lambda: None)):
    from studio import agent, film, live, shared, update


class Notes(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.live = self.root/"takes/.live"
        for module in (live, who): self.enterContext(patch.object(module, "FOLDER", self.live))
        for module in (film, update): self.enterContext(patch.object(module, "ROOT", self.root))
        self.enterContext(patch.object(who, "HERE", None))
        self.enterContext(patch.object(listen, "SAID", self.live/"said"))
        self.enterContext(patch.object(listen, "ROOT", self.root))
        self.enterContext(patch.object(listen, "understood", lambda notes, *a, **kw: [n for n, _ in notes]))
        self.enterContext(patch.dict(os.environ, CODEX_THREAD_ID="one", CLAUDE_CODE_SESSION_ID="", ASHEN_AS="", ASHEN_NOTES=""))
        self.one = who.current()
        self.box = self.live/"for"/self.one[0]["id"]
        self.file = self.box/"1.json"
        self.box.mkdir(parents=True)
        listen.SAID.mkdir()
        self.file.write_text('{"says":"here"}')
        self.addCleanup(listen.unsaid)

    def test_a_film_belongs_to_whoever_shows_it_unless_somebody_drew_it(self):
        films = [self.root/n for n in ("drawn.mp4", "brought.mp4")]
        for f in films: f.write_bytes(b"film")
        def maker(f): return json.loads((self.live/"made"/who.digest(str(f))).read_text())["who"][0]["id"]
        who.made(films[0])
        with patch.dict(os.environ, CODEX_THREAD_ID="two"), patch.object(who, "HERE", None), patch.object(live, "pull"):
            two = who.current()[0]["id"]
            for f in films: live.show(f)
        self.assertEqual([maker(f) for f in films], [self.one[0]["id"], two])

    def test_old_mailbox_and_two_sessions(self):
        self.assertFalse(list(listen.SAID.glob("*.json")))
        (listen.SAID/"2.json").write_text('{"to":[0.2,0.4]}')
        os.environ["CODEX_THREAD_ID"] = "two"
        who.seen()
        self.assertEqual(listen.heard(), [{"to": [.2,.4]}])
        listen.given()
        self.assertTrue(self.file.exists())
        who.HERE = self.one
        self.assertEqual(listen.heard(), [{"says": "here"}])
        listen.given()
        self.assertFalse(listen.waiting())

    def test_return_in_another_tree(self):
        for name in ("x", "y"):
            tree, book = self.root/name, self.root/".git/worktrees"/name
            tree.mkdir()
            book.mkdir(parents=True)
            (tree/".git").write_text(f"gitdir: {book}\n")
            (book/"gitdir").write_text(f"{tree}/.git\n")
        listen.ROOT, listen.SAID = tree, Path("takes/.live/said")
        other = self.root/"x"/self.file.relative_to(self.root)
        other.parent.mkdir(parents=True)
        other.write_text('{"says":"there"}')
        (self.live/"said/3.json").write_text("{}")
        with patch("subprocess.Popen", side_effect=AssertionError):
            self.assertCountEqual(listen.heard(), [{"says":"here"}, {"says":"there"}])
        self.assertTrue((self.live/"said/3.json").exists())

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

    def test_nested_elsewhere(self):
        other = self.root/"tree/takes/.live"
        picture = self.root/"still.png"
        picture.touch()
        os.environ["CLAUDE_CODE_SESSION_ID"] = "two"
        with patch.object(who, "FOLDER", other):
            who.seen()
            who.made(picture)
            self.assertFalse((other/"around").exists())
            self.assertEqual(listen.boxes(), [listen.SAID])
            self.assertEqual(len(json.loads((other/"made"/who.digest(str(picture))).read_text())["who"]), 2)
        self.assertTrue((self.live/"around"/self.one[0]["id"]).exists())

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

    def test_old_pictures_during_hand_on(self):
        pictures = self.live/"pictures"
        pictures.mkdir()
        claim = listen.SAID/f"1.{os.getpid()}"
        claim.write_text("{}")
        for name in ("1.jpg", "1-frame.jpg"):
            old = listen.SAID/name
            old.touch()
            os.utime(old, (1, 1))
            listen.tidy(listen.SAID)
            os.link(old, pictures/name)
        note = dict(seen=str(pictures/"1.jpg"), file=str(pictures/"1-frame.jpg"))
        claim.write_text(json.dumps(note))
        claim.replace(self.file)
        listen.tidy(listen.SAID)
        self.assertFalse(list(listen.SAID.iterdir()))
        self.assertEqual(listen.heard(), [note])
        self.assertTrue(all(Path(p).exists() for p in note.values()))

    def test_cached_guide(self):
        self.assertIn("person_watching", agent.run("guide", {"ask":"HAND"}))
        listen.given()
        again = agent.run("guide", {"ask":"HAND"})
        self.assertEqual(again["person_watching"], [{"says":"here","again":True}])
        self.assertNotIn("listen", again)

    def test_said_until_a_listener_takes_it(self):
        self.assertEqual(listen.heard(), [{"says":"here"}])
        listen.given()
        self.assertFalse(listen.waiting())
        self.assertEqual(listen.heard(), [{"says":"here","again":True}])
        listen.given()
        with patch.object(listen, "AGAIN", 0): self.assertFalse(listen.heard())
        with patch("sys.stdout", new_callable=StringIO) as out, patch.object(signal, "signal"):
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, [])
            self.addCleanup(signal.pthread_sigmask, signal.SIG_SETMASK, mask)
            listen.main(["--wait", "0"])
        self.assertEqual(json.loads(out.getvalue())["person_watching"], [{"says":"here","again":True}])
        self.assertFalse(list(listen.told()))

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

    def test_same_name(self):
        who.seen(name="Ivy")
        os.environ["CODEX_THREAD_ID"] = "two"
        who.seen(name="Ivy")
        second, = who.current()
        self.assertEqual(second["number"], 2)
        for kind in ("around", "names"):
            (self.live/kind/self.one[0]["id"]).unlink()       # the first still has a waiting note
        who.seen()
        self.assertEqual(json.loads((self.live/"names"/second["id"]).read_text())["number"], 2)
        os.environ["CODEX_THREAD_ID"] = "three"
        who.seen(name="Ivy")
        self.assertEqual(who.current()[0]["number"], 3)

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
        s = final.stat()
        stamp = json.loads((self.live/"made"/who.digest(str(final))).read_text())["stamp"]
        self.assertEqual(stamp, [s.st_size, s.st_mtime_ns, s.st_ino])
        draft.replace(final)
        os.utime(final, ns=(s.st_atime_ns, s.st_mtime_ns))
        self.assertNotEqual(final.stat().st_ino, stamp[2])
        with film.watch_folder(final, []) as folder:
            look = folder/"look.jpg"
            look.touch()
        self.assertTrue((self.live/"made"/who.digest(str(look))).exists())

    def test_sheet(self):
        sheet = self.root/"sheet.png"
        shared.put(sheet, agent.Image.new("RGB", (1, 1)))
        record = json.loads((self.live/"made"/who.digest(str(sheet))).read_text())
        self.assertEqual(record["who"], self.one)
        self.assertEqual(record["stamp"][2], sheet.stat().st_ino)

    def test_sweep(self):
        picture = self.root/"look.jpg"
        picture.touch()
        before = random.getstate()
        with patch.object(os, "listdir", side_effect=AssertionError) as listing:
            who.made(picture)
        listing.assert_not_called()
        self.assertEqual(before, random.getstate())
        record = self.live/"made"/who.digest(str(picture))
        self.assertTrue(record.exists())
        picture.unlink()
        live.sweep()
        self.assertFalse(record.exists())

    def test_failed_write(self):
        with self.assertRaises(TypeError): who.write(self.box/"new", object())
        self.assertEqual(list(self.box.iterdir()), [self.file])

    def test_old_sessions(self):
        self.file.unlink()
        os.environ["CODEX_THREAD_ID"] = "two"
        who.seen()
        second = who.current()[0]["id"]
        waiting = self.live/"for"/second
        waiting.mkdir()
        (waiting/"2.123").touch()
        retired = self.live/"numbers"/who.digest("Old name")
        retired.write_text(self.box.name+"\n")
        for kind in ("around", "names", "for", "numbers"):
            for file in (self.live/kind).iterdir(): os.utime(file, (1, 1))
        who.sweep()
        self.assertFalse(self.box.exists())
        self.assertFalse(retired.exists())
        for kind in ("around", "names"):
            self.assertEqual(list((self.live/kind).iterdir()), [self.live/kind/second])
        self.assertEqual((self.live/"numbers"/who.digest("Codex")).read_text().splitlines(), ["", second])
        os.environ["CODEX_THREAD_ID"] = "three"
        who.seen()
        self.assertEqual(who.current()[0]["number"], 1)

    def test_present_and_returning(self):
        self.file.unlink()
        with who.listening("Ivy"):
            for kind in ("around", "names", "for"):
                os.utime(self.live/kind/self.box.name, (1, 1))
            who.sweep()
            self.assertTrue(self.box.exists())
        who.seen()
        (self.live/".swept").unlink()
        who.sweep()
        self.assertTrue(self.box.exists())
        self.assertEqual(who.current()[0]["alias"], "Ivy")


if __name__ == "__main__":
    unittest.main()
