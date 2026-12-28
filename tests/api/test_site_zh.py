"""The Chinese project page (site/zh/index.html) follows the English one: it is
what tools/gen_site_zh.py writes from site/index.html and tools/site_zh.txt,
and assets/js/zh.js has the Chinese of the texts that site.js writes itself."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
PAGE = SITE / "zh" / "index.html"
TOOL = ROOT / "tools" / "gen_site_zh.py"
STRING = re.compile(r'"((?:[^"\\\n]|\\.)*)"|\'((?:[^\'\\\n]|\\.)*)\'')

# the source distribution carries the tests but neither the page nor the tool
pytestmark = pytest.mark.skipif(not (PAGE.exists() and TOOL.exists()),
                                reason="the project page is not part of this source tree")


def _strings():
    """String literals of site.js, without its line comments."""
    found = set()
    for line in (SITE / "assets/js/site.js").read_text(encoding="utf-8").splitlines():
        for double, single in STRING.findall(re.sub(r"(^|\s)//\s.*", "", line)):
            found.add(re.sub(r"\\(.)", r"\1", double or single))
    return found


def _texts():
    source = (SITE / "assets/js/zh.js").read_text(encoding="utf-8")
    body = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    return json.loads(body[body.index("{"):body.rindex("}") + 1])


def test_page_is_what_the_tool_writes():
    run = subprocess.run([sys.executable, str(TOOL), "--check"], capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr


def test_sentences_of_the_script_have_chinese():
    texts = _texts()
    prose = {s for s in _strings() if re.search(r"^[A-Z“][^<>=;#]* [^<>=;#]*[A-Za-z.”]$", s) and re.search("[a-z]{2}", s)}
    assert len(prose) > 40
    assert not {s for s in prose if s not in texts}


def test_no_chinese_text_is_left_over():
    strings = _strings()
    labels = (SITE / "index.html").read_text(encoding="utf-8")   # scheme table: assumption and tier of each scheme
    left = {key for key in _texts() if key not in strings and key.removesuffix(" tier") not in labels.replace("&quot;", '"')}
    assert not left


def test_both_pages_name_each_other():
    english, chinese = (p.read_text(encoding="utf-8") for p in (SITE / "index.html", PAGE))
    assert '<html lang="en"' in english and '<html lang="zh' in chinese
    assert 'href="zh/"' in english and 'href="../"' in chinese
    for page in (english, chinese):
        assert set(re.findall(r'hreflang="([\w-]+)"', page)) == {"en", "zh-CN", "x-default"}


@pytest.mark.parametrize("name", ["index.html", "zh/index.html"])
def test_local_files_of_the_page_exist(name):
    page = SITE / name
    for link in re.findall(r'(?:src|href|poster)="([^"#?]+)', page.read_text(encoding="utf-8")):
        if not re.match(r"[a-z]+:|docs/|(\.\./)docs/", link):
            target = (page.parent / link).resolve()
            assert target.exists(), link
