"""Read-only combined progress for the three students' two frozen benchmarks."""

import argparse
import json
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>三组盲抓学生评测</title><style>
body{font:16px system-ui;
max-width:1200px;
margin:28px auto;
padding:0 20px;
background:#f5f7fa;
color:#172a3a}
h1{font-size:26px}p{line-height:1.7}table{border-collapse:collapse;width:100%;background:white}
th,td{padding:11px 12px;text-align:left;border-bottom:1px solid #e2e7ed}a{color:#1763ad}
small{color:#536273}.scroll{overflow:auto;max-height:600px}progress{width:110px}#error{color:#a32}
select{padding:8px;margin:16px 0}h2{font-size:20px}</style>
<h1>三组盲抓学生：相同场景冻结评测</h1>
<p>A 纯关节 · B 关节＋指尖三维力 · C 纯指尖三维力。均使用第2000更新权重。<br>
每场最多30秒，物体在目标10厘米内连续保持2秒计成功；沿用教师的物体、随机种子与初态。
YCB每组1185场；GraspXL每组固定3028名单，其中原23个资产错误保留。</p>
<p id="stamp">正在读取…</p><p id="error"></p>
<div class="scroll"><table><thead><tr><th>学生</th><th>数据集</th><th>状态</th>
<th>完成／计划</th><th>成功／有效</th><th>成功率</th><th>错误</th><th>轨迹审计</th><th>下载</th>
</tr></thead><tbody id="summary"></tbody></table></div>
<p>运行中的成功率为暂计，待全部完成及轨迹审计通过后比较。原单姿态教师：YCB 902/1185（76.12%），
GraspXL 2106/3005有效场景（70.08%）。这是本项目相同协议对照，不能直接等同于论文成绩。</p>
<h2>逐物体结果</h2><select id="selection"></select>
<div class="scroll"><table><thead><tr><th>物体</th><th>尺度</th><th>完成／计划</th>
<th>成功／有效</th><th>成功率</th><th>错误</th></tr></thead>
<tbody id="objects"></tbody></table></div>
<script>
const pct=x=>x===null||x===undefined?'—':(100*x).toFixed(2)+'%';
const stages={prepared:'待启动',running:'运行中',complete:'完成',
failed:'异常停止',incomplete:'未完成'};
let records=[];
function cells(row,values){for(const v of values){let td=document.createElement('td');
td.textContent=v;row.append(td)}}
function detail(){let key=document.getElementById('selection').value;
let item=records.find(x=>x.key===key);
let body=document.getElementById('objects');
body.replaceChildren();

for(const v of item?.status?.per_variant||[]){let tr=document.createElement('tr');
cells(tr,[v.object_id,v.scale,v.completed+' / '+v.planned,v.successes+' / '+v.valid,
pct(v.success_rate),v.errors]);body.append(tr)}}
async function refresh(){try{let r=await fetch('/api/status',{cache:'no-store'});
if(!r.ok)throw Error(r.status);

let data=await r.json();
records=data.runs;
document.getElementById('stamp').textContent='自动刷新 · '+new Date().toLocaleString();

let table=document.getElementById('summary');table.replaceChildren();
let select=document.getElementById('selection');let previous=select.value;select.replaceChildren();
for(const item of records){let s=item.status||{};let tr=document.createElement('tr');
cells(tr,[item.label,item.dataset.toUpperCase(),stages[s.state]||s.state||'无法读取',
(s.completed??'—')+' / '+(s.planned??'—'),(s.successes??'—')+' / '+(s.valid??'—'),
pct(s.window_success_rate),s.errors??'—',s.trajectory_audit==='passed'?'通过':s.trajectory_audit||'待完成']);

let td=document.createElement('td');
for(const [name,label] of [['per_object_scale.csv','CSV'],
['protocol.json','设置']]){
let a=document.createElement('a');
a.href='/runs/'+item.key+'/'+name;
a.textContent=label;
td.append(a,' ')}tr.append(td);
table.append(tr);

let option=document.createElement('option');
option.value=item.key;
option.textContent=item.label+' · '+item.dataset.toUpperCase();
select.append(option)}
if(records.some(x=>x.key===previous))select.value=previous;detail();
document.getElementById('error').textContent=records.map(x=>x.status?.fatal_error||x.error||'').filter(Boolean).join('；');

}catch(e){document.getElementById('error').textContent='读取失败：'+e.message}}
document.getElementById('selection').onchange=detail;refresh();setInterval(refresh,10000);
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, plan, **kwargs):
        self.plan = plan
        super().__init__(*args, **kwargs)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            body, mime = PAGE.encode(), "text/html"
        elif path == "/api/status":
            rows = []
            for item in self.plan["runs"]:
                record = {k: item[k] for k in ("key", "label", "dataset")}
                try:
                    status_path = Path(item["output"]) / "status.json"
                    record["status"] = json.loads(status_path.read_text())
                except (OSError, ValueError) as error:
                    record["error"] = str(error)
                rows.append(record)
            body = json.dumps(dict(runs=rows), ensure_ascii=False).encode()
            mime = "application/json"
        elif path.startswith("/runs/"):
            pieces = path.split("/")
            allowed = {"status.json": "application/json", "protocol.json": "application/json",
                       "per_object_scale.csv": "text/csv"}
            item = next((x for x in self.plan["runs"] if len(pieces) == 4
                         and x["key"] == pieces[2]), None)
            if item is None or pieces[-1] not in allowed:
                self.send_error(404)
                return
            try:
                body = (Path(item["output"]) / pieces[-1]).read_bytes()
            except OSError:
                self.send_error(404)
                return
            mime = allowed[pieces[-1]]
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8775)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    keys = [item["key"] for item in plan["runs"]]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate evaluation keys")
    ThreadingHTTPServer(("0.0.0.0", args.port), partial(Handler, plan=plan)).serve_forever()


if __name__ == "__main__":
    main()
