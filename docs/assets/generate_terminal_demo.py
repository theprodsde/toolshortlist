# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Regenerate terminal-demo.svg/.cast from a real routing run."""
import pathlib, sys, json, html
root=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/"src"))
from toolshortlist import Catalogue, Router
cat=Catalogue.from_json(root/"data/github_mcp_catalogue.json")
r=Router(cat); flat=sum(t.schema_tokens for t in cat.tools)
queries=["list open pull requests in a repository","create a new issue with a title and body","search code for a function definition"]
lines=[("$ python3 examples/token_savings.py","cmd"),(f"catalogue: {len(cat.tools)} tools, flat ~{flat:,} schema tokens/turn","out")]
total=0
for q in queries:
    res=r.route(q,token_budget=1500,top_k=20); total+=res.estimated_tokens
    top=res.tools[0].tool.id if res.tools else "-"
    lines.append((f'route("{q}")',"cmd"))
    lines.append((f"  -> {top}  (+{len(res)-1} more, {res.estimated_tokens:,} tokens, {100*(1-res.estimated_tokens/flat):.1f}% saved)","ok"))
mean=total/len(queries)
lines.append((f"mean shortlist ~{mean:,.0f} vs flat {flat:,} = {100*(1-mean/flat):.1f}% fewer schema tokens","hl"))
lines.append(("caveat: saving counts only if the needed tool is shortlisted;","warn"))
lines.append(("expand with request_more_tools() and measure recall.","warn"))
# SVG animated reveal loop 12s
W,H=920,70+len(lines)*30+30
colors={"cmd":"#7ee787","out":"#c9d1d9","ok":"#79c0ff","hl":"#ffa657","warn":"#d29922"}
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="toolshortlist terminal demo: routing queries to a budgeted tool shortlist, about 92 percent fewer schema tokens">',
'<style>text{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:17px}.l{opacity:0;animation:show 12s infinite}@keyframes show{0%{opacity:0}4%{opacity:1}92%{opacity:1}100%{opacity:0}}</style>',
f'<rect width="{W}" height="{H}" rx="12" fill="#0d1117"/><circle cx="24" cy="24" r="7" fill="#ff5f57"/><circle cx="48" cy="24" r="7" fill="#febc2e"/><circle cx="72" cy="24" r="7" fill="#28c840"/><text x="96" y="30" fill="#8b949e">toolshortlist — terminal demo (real run, 98-tool catalogue)</text>']
for i,(txt,k) in enumerate(lines):
    parts.append(f'<text class="l" style="animation-delay:{i*0.9:.1f}s" x="28" y="{78+i*30}" fill="{colors[k]}">{html.escape(txt)}</text>')
parts.append('</svg>')
(root/"docs/assets/terminal-demo.svg").write_text("\n".join(parts))
# asciinema cast v2
cast=[json.dumps({"version":2,"width":110,"height":len(lines)+4,"title":"toolshortlist terminal demo"})]
t=0.5
for txt,k in lines:
    cast.append(json.dumps([round(t,2),"o",txt+"\r\n"])); t+=0.9
(root/"docs/assets/terminal-demo.cast").write_text("\n".join(cast)+"\n")
print("\n".join(x for x,_ in lines))
