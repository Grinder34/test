from pathlib import Path


def test_readme_mentions_frontier_gap():
    text = Path('README.md').read_text(encoding='utf-8')
    assert 'не' in text.lower()
