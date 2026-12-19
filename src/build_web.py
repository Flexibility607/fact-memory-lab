"""Inline the data, JS, styles and local third-party code. No network or build tools."""
from html import escape
import json
import base64
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT/"web"


def source(name):
    return (WEB/name).read_text(encoding="utf-8")


def build(data, out):
    icons=json.loads(source("vendor/lucide.json"))
    def icon(m):
        nodes=icons[m.group(1)]
        body="".join("<"+kind+" "+" ".join(
            f'{k}="{escape(str(v),quote=True)}"' for k,v in attrs.items() if k!="key"
        )+"/>" for kind,attrs in nodes)
        return ('<svg class="ui" aria-hidden="true" xmlns="http://www.w3.org/2000/svg" '
                'width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
                'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'+body+'</svg>')
    text=source("page.html")
    script="\n".join(source(n+".js") for n in ("common","encoding","theory","codec","session","init"))
    text=text.replace("/*__APP__*/",script)
    text=re.sub(r"@@([A-Za-z0-9]+)@@",icon,text)
    favicon=re.sub(r"@@([A-Za-z0-9]+)@@",icon,"@@ChartLine@@").replace("currentColor","#1164ad")
    text=text.replace("__ICON__",base64.b64encode(favicon.encode()).decode())
    text=text.replace("/*__STYLE__*/",source("theme.css"))
    text=text.replace("/*__LIVE__*/",source("live.js"))
    raw=(data/"web-data.json").read_text(encoding="utf-8")
    json.loads(raw)
    text=text.replace("__JSON__",raw.replace("<",r"\u003c"))
    notices="\n".join(source("vendor/"+n) for n in ("NOTICE","LICENSE","LUCIDE-LICENSE"))
    vendor="/*\n"+notices.replace("*/","* /")+"\n*/\n"+source("vendor/echarts.common.min.js")
    text=text.replace("/*__ECHARTS__*/",vendor.replace("</script",r"<\/script"))
    if "@@Arrow" in text or "<script src" in text or "__JSON__" in text:
        raise RuntimeError("Unresolved resource in page")
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(text,encoding="utf-8",newline="\n")
    print(out.name,out.stat().st_size,"bytes")


if __name__=="__main__":
    build(ROOT/"results",ROOT/"site"/"index.html")
