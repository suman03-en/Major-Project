import unittest
from unittest.mock import patch

from src.cli.menu import MenuItem, _action_extract_ner, build_menu_items, run_menu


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

    @patch("src.cli.menu._run_module")
    @patch("src.cli.menu.glob.glob", return_value=["extracted_jsons/sample_dataset.json"])
    def test_extract_ner_defaults_to_llm_provider(self, _mock_glob, mock_run_module) -> None:
        with patch("builtins.input", side_effect=["1", "", ""]):
            _action_extract_ner()

        mock_run_module.assert_called_once_with(
            "src.cli.extract_ner",
            "--input",
            "extracted_jsons/sample_dataset.json",
            "--provider",
            "llm",
            "--use-windowing",
        )


if __name__ == "__main__":
    unittest.main()
