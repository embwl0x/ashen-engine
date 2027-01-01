"""What has no name is called the same at every look at a shot."""
import unittest

TOWN = "s.city(size=80, seed=8, people=0, traffic=0)"


def shot(*lines):
    from studio.direct import Script
    body = "\n    ".join(("s.light((1, -.4, .5), 3, ambient=.4)", *lines, "s.camera((0, -4, 1.8), (0, 0, 1.2), 40)"))
    return Script("-", text=f"DURATION = 1\ndef build(s, t):\n    {body}\n".encode())


class Names(unittest.TestCase):
    def test_somebody_after_a_town_is_found_at_another_moment(self):
        # His clothes ask for him by name at other moments, where a town has no streets.
        script = shot(TOWN, "s.person((0, 0, 0), seed=3)")
        scene, _ = script.frame(0.)
        self.assertTrue(any(getattr(o, "known_as", None) for o in scene.objects), "The town has no parts of its own")
        self.assertEqual(list(script.moment(None, 0.)[0]), ["item1"])

    def test_what_follows_a_town_keeps_a_name_of_its_own(self):
        script = shot(TOWN, "s.add('box', '#888888', (0, 0, 1))", "s.add('box', '#888888', (1, 0, 1))", TOWN.replace("(", "((200, 0, 0), ", 1),
                      "s.add('box', '#888888', (2, 0, 1))")
        kept = []
        play = script.play
        def seen(stage, *a, **k):
            kept.append(stage)
            return play(stage, *a, **k)
        script.play = seen
        script.frame(0.)
        names = list(max(kept, key=lambda stage: len(stage.meshes)).meshes)          # the others are looks at the camera, without streets
        self.assertGreater(len(names), 5, "The towns have no parts of their own")
        self.assertEqual([k for k in names if "." not in k], [f"item{i}" for i in range(5)])


if __name__ == "__main__":
    unittest.main()
