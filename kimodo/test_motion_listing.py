"""What the list of tools shows, against the contracts that requests are held to."""
import json
import unittest

import motion_listing
import plugin

KEY = "ruyi.hyperlink/tool"


class ListingTests(unittest.TestCase):
    def test_every_field_is_still_named(self):
        for name, full in plugin.TOOLS.items():
            shown = plugin.LISTED[name]
            with self.subTest(name):
                self.assertEqual({k: v for k, v in shown.items() if k != "inputSchema"}, {k: v for k, v in full.items() if k != "inputSchema"})
                self.assertEqual(shown["inputSchema"]["properties"].keys(), full["inputSchema"]["properties"].keys())
                self.assertEqual({k: v for k, v in shown["inputSchema"].items() if k != "properties"}, {k: v for k, v in full["inputSchema"].items() if k != "properties"})

    def test_shown_contracts_are_shorter_and_never_stricter(self):
        size = lambda rows: len(json.dumps(list(rows.values()), ensure_ascii=False))  # noqa: E731
        self.assertLess(size(plugin.LISTED), .8*size(plugin.TOOLS))
        small = motion_listing.names(dict(type="object", additionalProperties=False, description="x", properties=dict(
            at=dict(type="array", minItems=3, maxItems=3, items=dict(type="number", minimum=-1, maximum=1)), kind=dict(type="string", enum=["a"], description="y"))))
        self.assertEqual(small, dict(type="object", properties=dict(at=dict(type="array", items=dict(type="number"), minItems=3, maxItems=3), kind=dict(type="string", enum=["a"]))))

    def test_nested_names_that_a_workbench_reads(self):
        props = plugin.LISTED["motion_audition"]["inputSchema"]["properties"]
        full = plugin.TOOLS["motion_audition"]["inputSchema"]["properties"]
        self.assertEqual(props["phases"]["items"]["properties"].keys(), full["phases"]["items"]["properties"].keys())
        self.assertEqual(props["criteria"]["properties"].keys(), full["criteria"]["properties"].keys())

    def test_every_tool_says_how_it_is_used(self):
        roles = {name: tool["_meta"][KEY] for name, tool in plugin.LISTED.items()}
        self.assertEqual(roles["kimodo_status"], dict(role="status", id="id", wait="wait"))
        self.assertEqual(roles["kimodo_cancel"], dict(role="cancel", id="id"))
        self.assertEqual({name for name, row in roles.items() if row["role"] == "submit"}, set(plugin.rlink.SUBMIT))
        self.assertEqual({name for name, row in roles.items() if row.get("gpu")}, {"kimodo_generate", "kimodo_score"})
        self.assertTrue(all(row["role"] == "info" for name, row in roles.items() if name not in plugin.rlink.SUBMIT and name not in ("kimodo_status", "kimodo_cancel")))


if __name__ == "__main__":
    unittest.main()
