import unittest
from unittest.mock import patch

from src.cli.menu import MenuItem, build_menu_items, run_menu


class TestMenuCLI(unittest.TestCase):
    def test_build_menu_items_non_empty(self) -> None:
        items = build_menu_items()
        self.assertGreaterEqual(len(items), 8)
        self.assertTrue(all(item.label and callable(item.action) for item in items))

    def test_run_menu_dispatches_selected_number_and_exits(self) -> None:
        called: list[str] = []
        items = [
            MenuItem("First Task", lambda: called.append("first")),
            MenuItem("Second Task", lambda: called.append("second")),
        ]

        with patch("builtins.input", side_effect=["invalid", "9", "2", "0"]):
            run_menu(items=items)

        self.assertEqual(called, ["second"])


if __name__ == "__main__":
    unittest.main()
