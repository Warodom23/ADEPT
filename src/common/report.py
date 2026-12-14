# -*- coding: utf-8 -*-
"""Write a self-contained HTML report (figures embedded) plus a Markdown copy."""
import base64
import csv
import html
import json
import os


class Report:
    def __init__(self, title, subtitle=""):
        self.title, self.subtitle = title, subtitle
        self.blocks = []          # (kind, payload)

    def h2(self, text):
        self.blocks.append(("h2", text))

    def p(self, text):
        self.blocks.append(("p", text))

    def bullets(self, items):
        self.blocks.append(("ul", list(items)))

    def figure(self, png_path, caption):
        self.blocks.append(("fig", (png_path, caption)))

    def table(self, header, rows, caption="", csv_path=None):
        rows = [list(r) for r in rows]
        if csv_path:
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows)
        self.blocks.append(("table", (header, rows, caption)))

    # ------------------------------------------------------------------ writers
    def write(self, out_dir, name="report"):
        os.makedirs(out_dir, exist_ok=True)
        self._html(os.path.join(out_dir, name + ".html"))
        self._md(os.path.join(out_dir, name + ".md"), out_dir)
        return os.path.join(out_dir, name + ".html")

    def _html(self, path):
        css = """
        :root{--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e1e0d9;--bg:#ffffff;--tint:#f4f3ef}
        @media (prefers-color-scheme: dark){:root{--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;
          --line:#2c2c2a;--bg:#1a1a19;--tint:#232322}}
        body{margin:0;background:var(--bg);color:var(--ink);
          font:15px/1.6 system-ui,-apple-system,"Segoe UI","Noto Sans Thai",sans-serif}
        main{max-width:980px;margin:0 auto;padding:32px 16px 64px}
        h1{font-size:26px;margin:0 0 4px} .sub{color:var(--ink2);margin:0 0 24px}
        h2{font-size:19px;margin:36px 0 8px;padding-top:12px;border-top:1px solid var(--line)}
        p,li{color:var(--ink)} figure{margin:18px 0;background:#fff;border-radius:8px;padding:8px}
        figure img{width:100%;height:auto;display:block}
        figcaption{color:#52514e;font-size:13px;margin-top:6px}
        .tw{overflow-x:auto;margin:12px 0} table{border-collapse:collapse;font-size:13px;min-width:60%}
        th{text-align:left;color:var(--ink2);font-weight:600;border-bottom:2px solid var(--line);padding:6px 8px}
        td{border-bottom:1px solid var(--line);padding:6px 8px;vertical-align:top;font-variant-numeric:tabular-nums}
        caption{caption-side:top;text-align:left;color:var(--ink2);font-size:13px;padding-bottom:6px}
        """
        out = ["<!doctype html><html lang='en'><head><meta charset='utf-8'>",
               "<meta name='viewport' content='width=device-width, initial-scale=1'>",
               "<title>%s</title><style>%s</style></head><body><main>" % (html.escape(self.title), css),
               "<h1>%s</h1><p class='sub'>%s</p>" % (html.escape(self.title), html.escape(self.subtitle))]
        for kind, x in self.blocks:
            if kind == "h2":
                out.append("<h2>%s</h2>" % html.escape(x))
            elif kind == "p":
                out.append("<p>%s</p>" % html.escape(x))
            elif kind == "ul":
                out.append("<ul>" + "".join("<li>%s</li>" % html.escape(i) for i in x) + "</ul>")
            elif kind == "fig":
                png, cap = x
                with open(png, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode()
                out.append("<figure><img alt='%s' src='data:image/png;base64,%s'><figcaption>%s"
                           "</figcaption></figure>" % (html.escape(cap), b64, html.escape(cap)))
            elif kind == "table":
                header, rows, cap = x
                t = ["<div class='tw'><table>"]
                if cap:
                    t.append("<caption>%s</caption>" % html.escape(cap))
                t.append("<tr>" + "".join("<th>%s</th>" % html.escape(str(h)) for h in header) + "</tr>")
                for r in rows:
                    t.append("<tr>" + "".join("<td>%s</td>" % html.escape(str(c)) for c in r) + "</tr>")
                t.append("</table></div>")
                out.append("".join(t))
        out.append("</main></body></html>")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(out))

    def _md(self, path, out_dir):
        L = ["# " + self.title, "", self.subtitle, ""]
        for kind, x in self.blocks:
            if kind == "h2":
                L += ["## " + x, ""]
            elif kind == "p":
                L += [x, ""]
            elif kind == "ul":
                L += ["- " + i for i in x] + [""]
            elif kind == "fig":
                png, cap = x
                L += ["![%s](%s)" % (cap, os.path.relpath(png, out_dir)), "", "*" + cap + "*", ""]
            elif kind == "table":
                header, rows, cap = x
                if cap:
                    L += ["**" + cap + "**", ""]
                L.append("| " + " | ".join(str(h) for h in header) + " |")
                L.append("|" + "---|" * len(header))
                for r in rows:
                    L.append("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |")
                L.append("")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(L))


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=str)
