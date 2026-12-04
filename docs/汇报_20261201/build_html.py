"""汇报.md -> 汇报.html：pandoc 出正文，再把指向 mp4 的链接换成内嵌 <video>。

docx 里放不进会动的视频，所以图文版给 Word，能播的版本给这个 html：
两个版本共用同一份 md 母本，不会写着写着就分叉。"""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD = HERE / "汇报.md"
HTML = HERE / "汇报.html"
CSS = """
body{font-family:"Microsoft YaHei","Segoe UI",sans-serif;max-width:920px;margin:2em auto;
     padding:0 1.2em;line-height:1.75;color:#1c1c1c}
h1{border-bottom:3px solid #2b6cb0;padding-bottom:.3em}
h2{border-left:5px solid #2b6cb0;padding-left:.5em;margin-top:2em}
table{border-collapse:collapse;width:100%;margin:1em 0}
th,td{border:1px solid #c8c8c8;padding:.45em .6em;font-size:.95em}
th{background:#eef3fa}
img{max-width:100%;height:auto;display:block;margin:.8em auto;border:1px solid #ddd}
video{width:100%;max-width:760px;display:block;margin:1em auto;border:1px solid #ccc;background:#000}
code,pre{font-family:Consolas,monospace;background:#f5f5f5;border-radius:4px}
pre{padding:.8em;overflow-x:auto}
figcaption,.cap{text-align:center;color:#555;font-size:.9em}
"""
LINK = re.compile(
    r'<a href="([^"]+\.mp4)">(.*?)</a>', re.S)


def main():
    body = subprocess.run(
        ["pandoc", str(MD), "--from", "gfm+raw_html", "--to", "html",
         "--resource-path", str(HERE), "--toc", "--toc-depth=2"],
        check=True, capture_output=True, text=True, encoding="utf-8").stdout
    # 指向本地 mp4 的链接换成内嵌播放器（路径相对 html 本身，整个文件夹拷走也能播）
    body = LINK.sub(
        lambda m: '<video controls preload="metadata" src="%s"></video>'
                  '<div class="cap">%s</div>' % (m.group(1), m.group(2)), body)
    HTML.write_text(
        '<!doctype html><html lang="zh"><head><meta charset="utf-8">'
        '<title>细胞培养仿真环境 · 阶段汇报</title><style>%s</style></head>'
        '<body>%s</body></html>' % (CSS, body), encoding="utf-8")
    print("built:", HTML.name, HTML.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
