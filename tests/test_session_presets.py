import unittest

from session_presets import apply_preset, get_preset, list_presets


class TestSessionPresets(unittest.TestCase):
    def test_list_presets_returns_builtins(self):
        presets = list_presets()
        self.assertGreaterEqual(len(presets), 4)
        ids = {p["id"] for p in presets}
        self.assertTrue({"code_debugger", "study_buddy", "writing_editor", "project_planner"} <= ids)

    def test_get_preset_case_insensitive(self):
        preset = get_preset("  CODE_DEBUGGER ")
        self.assertIsNotNone(preset)
        self.assertEqual(preset.name, "Code Debugger")

    def test_apply_preset_builds_payload(self):
        payload = apply_preset("study_buddy", "recursion")
        self.assertEqual(payload["preset_id"], "study_buddy")
        self.assertIn("recursion", payload["prompt"])
        self.assertTrue(0.0 <= payload["temperature"] <= 1.0)

    def test_apply_preset_unknown_raises(self):
        with self.assertRaises(ValueError):
            apply_preset("nonexistent_preset")
