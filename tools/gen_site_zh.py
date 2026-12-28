"""Write the Chinese project page, ``site/zh/index.html``, from the English one and ``tools/site_zh.txt``.

``site_zh.txt`` holds the pairs: an English piece on one line, its Chinese on the next, a blank line between pairs.
A piece is the content of the smallest element that has text of its own, with its inline tags. ``=`` keeps the
English. Programs keep their code; their comments are translated. ``<wbr>`` marks where a Chinese headline may break.

    python tools/gen_site_zh.py           # write the page
    python tools/gen_site_zh.py --check   # fail if the page or a pair is out of date
    python tools/gen_site_zh.py --list    # print the pieces that have no pair yet
"""

import pathlib
import re
import sys
from html.parser import HTMLParser

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE, TEXTS, TARGET = ROOT / "site/index.html", ROOT / "tools/site_zh.txt", ROOT / "site/zh/index.html"
URL = "https://spire-studio.github.io/pyfe4ai/"
VOID = {"meta", "link", "br", "img", "input", "source", "hr"}
SPOKEN = {"aria-label", "alt", "data-label"}  # the attributes that a reader sees or hears
META = {"description", "og:title", "og:description", "og:image:alt", "twitter:image:alt"}


class Tree(HTMLParser):
    """The elements of a page with the places of their contents in the source."""

    def __init__(self, page):
        super().__init__(convert_charrefs=False)
        self.lines = [0]
        for line in page.splitlines(keepends=True):
            self.lines.append(self.lines[-1] + len(line))
        self.root = {"tag": "", "kids": [], "attrs": {}, "text": False}
        self.stack, self.spoken, self.page = [self.root], [], page
        self.feed(page)
        assert len(self.stack) == 1, f"<{self.stack[-1]['tag']}> is not closed"

    def at(self):
        line, column = self.getpos()
        return self.lines[line - 1] + column

    def handle_starttag(self, tag, attrs, closed=False):
        start, raw, attrs = self.at(), self.get_starttag_text(), dict(attrs)
        node = {"tag": tag, "attrs": attrs, "kids": [], "text": False, "start": start, "open": start + len(raw)}
        self.stack[-1]["kids"].append(node)
        for name, value in attrs.items():
            if value and (name in SPOKEN or name == "content" and (attrs.get("name") or attrs.get("property")) in META):
                place = start + re.search(rf'\s{name}="', raw).end()
                self.spoken.append((place, place + len(value)))
        if closed or tag in VOID:
            node["close"] = node["end"] = node["open"]
        else:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs, closed=True)

    def handle_endtag(self, tag):
        node = self.stack.pop()
        assert node["tag"] == tag, f"line {self.getpos()[0]}: </{tag}> closes <{node['tag']}>"
        node["close"] = self.at()
        node["end"] = node["close"] + len(tag) + 3

    def handle_data(self, data):
        if data.strip():
            self.stack[-1]["text"] = True

    def handle_entityref(self, name):
        self.stack[-1]["text"] = True

    handle_charref = handle_entityref


def words(piece):
    """Whether a piece has words outside its tags and code."""
    piece = re.sub(r"<code\b.*?</code>|<[^>]*>|&\w+;", " ", piece, flags=re.S)
    return bool(re.search(r"[A-Za-z]{2}", piece))


def pieces(page):
    """The places of the pieces of a page: ``(start, end)``."""
    tree, found = Tree(page), []

    def visit(node):
        if node["tag"] in {"script", "style"}:
            return
        if node["tag"] in {"pre", "code"}:
            for kid in node["kids"]:
                if kid["attrs"].get("class") == "cm":
                    found.append((kid["open"], kid["close"]))
                visit({**kid, "tag": "code"})
            return
        if not node["text"]:
            for kid in node["kids"]:
                visit(kid)
            return
        start, end = node["open"], node["close"]
        for kid in node["kids"]:  # an icon or a bar before the text is not a part of the piece
            if page[start : kid["start"]].strip() or kid["tag"] not in {"svg", "i", "input"}:
                break
            start = kid["end"]
        found.append((start, end))

    visit(tree.root)
    return sorted(p for p in found + tree.spoken if words(page[slice(*p)]))


STATUS = {"reviewed": "已审查", "experimental": "实验性", "unreviewed": "未审查", "known-insecure": "已知不安全"}
ONE = "|".join(STATUS)
KEEP = re.compile(r"[\d.]+ (ms|B)|[0-9a-f]{2}( [0-9a-f]{2})+|\w+\.(py|bib)|DDH|Damgård|Paillier|LWE|Ring-LWE|FE|HE|MPC|DP|TEE|PyPI|GitHub|DMPT25")


def by_rule(piece):
    """The Chinese of a piece that follows a pattern: a name, a scheme with its status, or a list of them."""
    if KEEP.fullmatch(piece):
        return piece
    if match := re.fullmatch(rf"(<b[^>]*>\d+</b>|\S+/\S+,) ({ONE})", piece):
        return f"{match[1].replace(',', '，')}{' ' if '<b' in piece else ''}{STATUS[match[2]]}"
    if match := re.fullmatch(r"(\d+) schemes?: (.*)", piece):
        text = re.sub(rf" ({ONE}) \(", lambda m: f" {STATUS[m[1]]}（", match[2])
        text = re.sub(r"stable, experimental: (\S+) tier\)", r"稳定层，\1 为实验性）", text).replace("known-insecure tier)", "已知不安全层）")
        text = text.replace("experimental tier)", "实验层）").replace("stable tier)", "稳定层）").replace(", refused under standard", "，standard 下拒绝使用")
        return f"{match[1]} 个方案：" + text.replace(", ", "；")
    return None


def norm(piece):
    return " ".join(piece.split())


def read_texts():
    pairs = {}
    for block in re.split(r"\n\s*\n", TEXTS.read_text(encoding="utf-8").strip()):
        lines = [line for line in block.splitlines() if not line.startswith("## ")]
        if not lines:
            continue
        assert len(lines) == 2, f"not a pair: {block!r}"
        assert lines[0] not in pairs, f"twice: {lines[0]!r}"
        pairs[lines[0]] = lines[1]
    return pairs


def numbers(piece):
    return sorted(re.findall(r"\d+(?:[.,]\d+)*", re.sub(r"<[^>]*>|PyFE4AI", " ", piece)))


def render():
    page, pairs = SOURCE.read_text(encoding="utf-8"), read_texts()
    out, last, used, missing = [], 0, set(), []
    for start, end in pieces(page):
        piece = page[start:end]
        key = norm(piece)
        used.add(key)
        ruled = by_rule(key)
        if key not in pairs and not ruled:
            missing.append(key)
            continue
        text = ruled or (key if pairs[key] == "=" else pairs[key])
        lead, tail = re.match(r"\s*", piece).group(), re.search(r"\s*$", piece).group()
        out += [page[last:start], lead, text, tail]
        last = end
    out = "".join(out) + page[last:]
    problems = [f"no Chinese for: {k}" for k in dict.fromkeys(missing)]
    problems += [f"not on the page any more: {k}" for k in pairs if k not in used]
    problems += [f"other numbers: {k} -> {v}" for k, v in pairs.items() if v != "=" and numbers(k) != numbers(v)]
    problems += [f"other tags: {k} -> {v}" for k, v in pairs.items() if v != "=" and sorted(re.findall(r"<[^>]*>", k)) != sorted(re.findall(r"<(?!wbr)[^>]*>", v))]

    def swap(old, new, count=1):
        nonlocal out
        assert out.count(old) == count, (out.count(old), old)
        out = out.replace(old, new)

    swap('<html lang="en">', '<html lang="zh-CN">')
    swap("<!DOCTYPE html>", "<!DOCTYPE html>\n<!-- written by tools/gen_site_zh.py from ../index.html and tools/site_zh.txt: change those -->")
    swap(f'<link rel="canonical" href="{URL}">', f'<link rel="canonical" href="{URL}zh/">')
    swap(f'<meta property="og:url" content="{URL}">', f'<meta property="og:url" content="{URL}zh/">')
    swap('<a class="lg" href="zh/" lang="zh-CN" hreflang="zh-CN">中文</a>', '<a class="lg" href="../" lang="en" hreflang="en">English</a>', 2)
    ver = re.search(r'assets/js/site\.js(\?v=[\d.]+)"', page).group(1)  # zh.js goes with the version of the English page's script
    swap('<script src="assets/js/site.js', f'<script src="assets/js/zh.js{ver}" defer></script>\n<script src="assets/js/site.js')
    out = out.replace("poster-en.webp", "poster-zh.webp").replace("one-key-en.mp4", "one-key-zh.mp4")
    out = re.sub(r'(\s(?:href|src|poster)=")(?=(?:docs|assets)/)', r"\1../", out)
    return out, problems


def main():
    if "--list" in sys.argv:
        page, pairs = SOURCE.read_text(encoding="utf-8"), read_texts() if TEXTS.exists() else {}
        for key in dict.fromkeys(norm(page[slice(*p)]) for p in pieces(page)):
            if key not in pairs and not by_rule(key):
                print(key)
        return 0
    page, problems = render()
    if "--check" in sys.argv and (not TARGET.exists() or TARGET.read_text(encoding="utf-8") != page):
        problems.append("site/zh/index.html is out of date: run tools/gen_site_zh.py")
    print("\n".join(problems), file=sys.stderr)
    if problems:
        return 1
    if "--check" not in sys.argv:
        TARGET.parent.mkdir(exist_ok=True)
        TARGET.write_text(page, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
