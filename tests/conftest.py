"""테스트 공통 준비물."""

import pytest

from experiment_repo import ExperimentRepo


@pytest.fixture
def repo(tmp_path, monkeypatch, capsys):
    """한글·공백·괄호가 든 경로에 만든 임시 git 저장소 (스펙 3 명령줄 테스트용)."""
    return ExperimentRepo(tmp_path, monkeypatch, capsys)
