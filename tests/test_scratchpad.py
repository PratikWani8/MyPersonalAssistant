import tempfile
import unittest
from pathlib import Path

from scratchpad import ScratchpadManager


class TestScratchpad(unittest.TestCase):
    def test_add_list_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "notes.json"
            mgr = ScratchpadManager(db)
            note = mgr.add_note("API Idea", "Use FastAPI for local bridge", tags=["Python", "API"])
            self.assertEqual(note["tags"], ["api", "python"])

            mgr2 = ScratchpadManager(db)
            self.assertEqual(len(mgr2.list_notes()), 1)
            self.assertEqual(mgr2.list_notes(tag="python")[0]["title"], "API Idea")

    def test_search_pin_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "notes.json"
            mgr = ScratchpadManager(db)
            n1 = mgr.add_note("First", "Alpha content", tags=["misc"])
            n2 = mgr.add_note("Second", "Beta content", tags=["urgent"], pinned=True)

            listed = mgr.list_notes()
            self.assertEqual(listed[0]["id"], n2["id"])

            self.assertEqual(len(mgr.search_notes("beta")), 1)
            self.assertTrue(mgr.toggle_pin(n1["id"]))
            self.assertTrue(mgr.delete_note(n2["id"]))
            self.assertEqual(len(mgr.list_notes()), 1)

    def test_empty_content_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ScratchpadManager(Path(tmp) / "notes.json")
            with self.assertRaises(ValueError):
                mgr.add_note("Empty", "   ")
