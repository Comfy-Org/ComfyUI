"""Tests verifying UTF-8 encoding when reading and writing users.json."""

import json
import os
import tempfile
from unittest.mock import patch

import folder_paths
from app.user_manager import UserManager


def test_user_manager_reads_utf8_users_file():
    with tempfile.TemporaryDirectory() as temp_dir:
        original_dir = folder_paths.get_user_directory()
        folder_paths.set_user_directory(temp_dir)
        try:
            users_file = os.path.join(temp_dir, "users.json")
            expected = {"default": "default", "cafe_user": "Café — 日本語"}
            with open(users_file, "w", encoding="utf-8") as f:
                json.dump(expected, f, ensure_ascii=False)

            with patch("app.user_manager.args") as mock_args:
                mock_args.multi_user = True
                manager = UserManager()

            assert manager.users == expected
        finally:
            folder_paths.set_user_directory(original_dir)
