#!/usr/bin/env python3
"""Local dashboard for the Sufficiency-Aware QASPER RAG pipeline.

Put this file next to main.py, then run:

    python dashboard.py                # http://127.0.0.1:8000
    python dashboard.py --port 8080

The page takes one question, runs `python main.py --split test --query "<question>"`
and streams everything the pipeline prints (stdout and stderr) into a terminal pane.
Uses only the Python standard library, so there is nothing extra to install.
"""

import argparse
import codecs
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "main.py"
SPLIT = "test"
MAX_QUERY_CHARS = 1000

CACHE_FILE = ROOT / ".dashboard_cache.json"  # saved pipeline outputs, so repeated demo questions are instant
_lock = threading.Lock()
_cache_lock = threading.Lock()
_current = None  # the pipeline process that is currently running, if any


def cache_key(query):
    return SPLIT + "|" + " ".join(query.lower().split())


def cache_get(key):
    with _cache_lock:
        try:
            return json.loads(CACHE_FILE.read_text("utf-8")).get(key)
        except (OSError, ValueError):
            return None


def cache_put(key, output, seconds):
    with _cache_lock:
        try:
            data = json.loads(CACHE_FILE.read_text("utf-8"))
        except (OSError, ValueError):
            data = {}
        data[key] = {"output": output, "seconds": round(seconds, 1)}
        CACHE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")


def build_command(query):
    """The exact command the dashboard runs (kept separate so tests can check it)."""
    return [sys.executable, "-u", str(MAIN), "--split", SPLIT, "--query", query]


def start_pipeline(query):
    """Start main.py for this query, stopping any earlier run first."""
    global _current
    cmd = build_command(query)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", NO_COLOR="1")
    with _lock:
        if _current is not None and _current.poll() is None:
            _current.kill()
        _current = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        return _current


class Handler(BaseHTTPRequestHandler):
    server_version = "SufficiencyDashboard/1.0"

    def log_message(self, fmt, *args):  # keep the server console quiet
        pass

    def _reply(self, status, body, content_type="text/plain; charset=utf-8"):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._reply(200, PAGE, "text/html; charset=utf-8")
        elif path == "/health":
            self._reply(200, json.dumps({"ok": True, "main_found": MAIN.exists()}), "application/json")
        else:
            self._reply(404, "Not found")

    def do_POST(self):
        if urlparse(self.path).path != "/run":
            return self._reply(404, "Not found")
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length))
            query = str(payload.get("query", "")).strip()
            use_cache = payload.get("use_cache", True) is not False
        except (ValueError, AttributeError):
            return self._reply(400, "Send a JSON body like {\"query\": \"...\"}.")
        if not query:
            return self._reply(400, "The question is empty.")
        if len(query) > MAX_QUERY_CHARS:
            return self._reply(400, "The question is longer than %d characters." % MAX_QUERY_CHARS)
        if not MAIN.exists():
            return self._reply(500, "main.py not found next to dashboard.py (looked in %s)." % ROOT)

        # No Content-Length: the response streams until the connection closes.
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        key = cache_key(query)
        hit = cache_get(key) if use_cache else None
        if hit:  # replay a saved successful run instead of calling Gemini again
            try:
                self.wfile.write(("[replayed from saved run, originally %.1fs]\n" % hit["seconds"]).encode("utf-8"))
                for line in hit["output"].splitlines(True):
                    self.wfile.write(line.encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.02)
                self.wfile.write(b"\n[process exited with code 0 after 0.0s]\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return

        started = time.perf_counter()
        captured = []
        proc = start_pipeline(query)
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            while True:
                chunk = os.read(proc.stdout.fileno(), 4096)
                if not chunk:
                    break
                text = decoder.decode(chunk)
                captured.append(text)
                self.wfile.write(text.encode("utf-8"))
                self.wfile.flush()
            code = proc.wait()
            elapsed = time.perf_counter() - started
            if code == 0 and use_cache:
                cache_put(key, "".join(captured), elapsed)
            self.wfile.write(
                ("\n[process exited with code %d after %.1fs]\n" % (code, elapsed)).encode("utf-8")
            )
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the browser tab closed or the user pressed Stop
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sufficiency-Aware QASPER RAG</title>
<style>
:root{--bg:#eef1f4;--card:#fff;--ink:#14202b;--mut:#5a6b78;--line:#d3dce3;--acc:#1f6f8b;--acc-ink:#fff;
--ok:#12805c;--okbg:#e0f4ec;--bad:#b3362b;--badbg:#fbe6e3;--warn:#946200;--warnbg:#fbf0d4;--bar:#1f6f8b;--term:#0e1820;--termt:#cfdce5}
@media(prefers-color-scheme:dark){:root{--bg:#0d1217;--card:#141d25;--ink:#e2eaf0;--mut:#8fa2b0;--line:#25343f;--acc:#6cc0e0;--acc-ink:#0d1217;
--ok:#5fd3a6;--okbg:#10291f;--bad:#ff9186;--badbg:#321a18;--warn:#f0c46a;--warnbg:#30260d;--bar:#6cc0e0;--term:#070c10}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:32px 22px 48px}
h1{margin:0;font:600 1.9rem/1.2 "Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;letter-spacing:-.01em}
.sub{margin:6px 0 22px;color:var(--mut);max-width:70ch}
h2{margin:0 0 12px;font:600 1.05rem/1.3 "Iowan Old Style",Palatino,Georgia,serif}
.ask{display:flex;gap:8px;flex-wrap:wrap}
input{flex:1;min-width:220px;padding:13px 15px;font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:8px}
button{font:inherit;font-weight:600;padding:0 22px;min-height:46px;border-radius:8px;border:1px solid transparent;cursor:pointer}
#go{background:var(--acc);color:var(--acc-ink)}#go:disabled{opacity:.45;cursor:not-allowed}
.ghost{background:transparent;color:var(--ink);border-color:var(--line)}
:focus-visible{outline:3px solid var(--acc);outline-offset:2px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 24px}
.chip{min-height:0;padding:5px 12px;font-weight:500;font-size:.85rem;border-radius:99px;background:transparent;color:var(--mut);border:1px solid var(--line)}
.chip:hover{color:var(--ink);border-color:var(--acc)}
.track{display:grid;grid-template-columns:1fr 1fr 1fr;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px 14px;position:relative}
.track:before{content:"";position:absolute;left:16.6%;right:16.6%;top:34px;height:2px;background:var(--line)}
.stg{position:relative;text-align:center;color:var(--mut)}
.node{width:34px;height:34px;margin:0 auto 8px;border-radius:50%;background:var(--card);border:2px solid var(--line);display:grid;place-items:center;font-weight:700;font-size:.9rem}
.stg b{display:block;color:var(--ink);font-weight:600}.stg small{display:block;min-height:1.4em}
.stg.active .node{border-color:var(--acc);color:var(--acc);animation:pulse 1.2s ease-in-out infinite}
.stg.done .node{background:var(--acc);border-color:var(--acc);color:var(--acc-ink)}
.stg.ok .node{background:var(--ok);border-color:var(--ok);color:var(--card)}
.stg.bad .node{background:var(--bad);border-color:var(--bad);color:var(--card)}
.stg.warn .node{background:var(--warn);border-color:var(--warn);color:var(--card)}
@keyframes pulse{50%{box-shadow:0 0 0 6px color-mix(in srgb,var(--acc) 22%,transparent)}}
@media(prefers-reduced-motion:reduce){.stg.active .node{animation:none}}
.grid{display:grid;gap:20px;margin-top:20px}
@media(min-width:980px){.grid{grid-template-columns:5fr 6fr;align-items:start}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px}
.verdict{display:none;padding:12px 14px;border-radius:8px;margin-bottom:14px;font-weight:600}
.verdict small{display:block;font-weight:400;color:var(--ink);opacity:.85}
.verdict.ok{display:block;background:var(--okbg);color:var(--ok)}.verdict.bad{display:block;background:var(--badbg);color:var(--bad)}.verdict.warn{display:block;background:var(--warnbg);color:var(--warn)}
.answer{white-space:pre-wrap;overflow-wrap:anywhere;font:1rem/1.65 "Iowan Old Style",Georgia,serif}
.empty{color:var(--mut)}
.meta{display:flex;gap:16px;flex-wrap:wrap;margin-top:14px;color:var(--mut);font-size:.85rem}
.ev{border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin-bottom:10px}
.ev .top{display:flex;justify-content:space-between;gap:10px;font-weight:600}
.ev .sec{overflow-wrap:anywhere}.ev .sc{font-variant-numeric:tabular-nums;color:var(--acc)}
.ev .ids{color:var(--mut);font-size:.8rem;margin:2px 0 6px}
.bars{height:6px;border-radius:3px;background:var(--line);overflow:hidden;margin:6px 0 8px}.bars i{display:block;height:100%;background:var(--bar)}
.ev p{margin:0;font-size:.9rem;overflow-wrap:anywhere}
.round{color:var(--mut);font-size:.85rem;margin:14px 0 8px}
details{margin-top:20px}summary{cursor:pointer;color:var(--mut);font-weight:600}
#raw{margin:10px 0 0;padding:14px 16px;max-height:340px;overflow:auto;background:var(--term);color:var(--termt);border-radius:8px;
font:13px/1.5 ui-monospace,"SF Mono",Menlo,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
.hd{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px}.hd h2{margin:0}
.sm{min-height:0;padding:4px 12px;font-size:.82rem}
.badge{color:var(--mut);font-size:.85rem;font-variant-numeric:tabular-nums}
.card.col{display:flex;flex-direction:column;height:clamp(440px,64vh,640px)}
.scroll{flex:1;min-height:0;overflow:auto;padding-right:6px;scrollbar-width:thin;scrollbar-color:var(--line) transparent}
.scroll::-webkit-scrollbar{width:8px}.scroll::-webkit-scrollbar-thumb{background:var(--line);border-radius:4px}
.meta{min-height:1.4em}
.ev{cursor:pointer;transition:border-color .15s,background .15s}.ev:hover{border-color:var(--acc)}.ev.open{background:color-mix(in srgb,var(--acc) 7%,var(--card))}
.ev p{display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}.ev.open p{display:block}
.ev .rk{display:inline-grid;place-items:center;min-width:24px;height:24px;margin-right:8px;border-radius:6px;background:var(--acc);color:var(--acc-ink);font-size:.8rem}
.pills{display:flex;gap:6px;flex-wrap:wrap;margin:2px 0 4px}.pill{font-size:.76rem;padding:1px 8px;border-radius:99px;border:1px solid var(--line);color:var(--mut)}
.more{display:block;margin-top:6px;color:var(--acc);font-size:.8rem}.more:after{content:"Show full paragraph"}.ev.open .more:after{content:"Collapse"}
.bars i{transform-origin:left;animation:grow .7s ease-out}@keyframes grow{from{transform:scaleX(0)}}
.sk{height:96px;border-radius:8px;margin-bottom:10px;background:linear-gradient(90deg,var(--line),transparent,var(--line));background-size:200% 100%;animation:sh 1.3s linear infinite;opacity:.5}
@keyframes sh{to{background-position:-200% 0}}
@media(prefers-reduced-motion:reduce){.sk,.bars i{animation:none}}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px}.row>span{color:var(--mut);font-size:.85rem;min-width:92px}
#chips{margin:10px 0 6px}#hist{margin:0 0 22px}#hist>span{color:var(--mut);font-size:.85rem;min-width:92px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;background:var(--mut)}.dot.ok{background:var(--ok)}.dot.bad{background:var(--bad)}.dot.warn{background:var(--warn)}
.how{color:var(--mut);max-width:80ch;margin:10px 0 0}.how b{color:var(--ink)}
input[type=checkbox]{flex:none;min-width:0;width:auto;padding:0;margin:0}
.opt{display:inline-flex;align-items:center;gap:8px;color:var(--mut);font-size:.85rem;margin:-6px 0 18px;cursor:pointer}
</style>
</head>
<body>
<div class="wrap">
  <h1>Sufficiency-Aware QASPER RAG</h1>
  <p class="sub">Ask a question about the QASPER test papers. The pipeline retrieves evidence, checks whether it is enough to answer, then responds with a grounded answer or abstains.</p>

  <form class="ask" id="form" autocomplete="off">
    <input id="q" type="text" placeholder="What is the seed lexicon?" aria-label="Question" maxlength="1000" autofocus>
    <button id="go" type="submit">Run pipeline</button>
    <button id="stop" class="ghost" type="button" hidden>Stop</button>
  </form>
  <div id="chips"></div><div class="chips" id="hist"></div>
  <label class="opt"><input type="checkbox" id="cache" checked> Reuse the saved result when I repeat a question (instant)</label>

  <div class="track" id="track" aria-label="Pipeline progress"></div>

  <div class="grid">
    <section class="card col" aria-live="polite">
      <div class="hd"><h2>Answer</h2><button type="button" id="copy" class="ghost sm" hidden>Copy answer</button></div>
      <div class="scroll"><div class="verdict" id="verdict"></div><div class="answer empty" id="answer">Run a question to see the answer here.</div></div>
      <div class="meta" id="meta"></div>
    </section>
    <section class="card col">
      <div class="hd"><h2>Retrieved evidence</h2><span class="badge" id="evcount"></span></div>
      <div class="scroll" id="evidence"></div>
    </section>
  </div>

  <details><summary>How this works</summary>
    <p class="how">1. <b>Retrieve:</b> your question is matched against every paragraph of the test papers with dense embeddings and BM25, and the five best paragraphs are kept.
    2. <b>Check sufficiency:</b> Gemini reads only those paragraphs and decides whether they contain enough to answer.
    3. <b>Answer or abstain:</b> if the evidence is sufficient, Gemini writes an answer grounded in it. If not, the pipeline declines instead of guessing.
    Click an evidence card to read the full paragraph.</p></details>
  <details><summary>Raw pipeline log</summary><pre id="raw"></pre></details>
</div>

<script>
const $ = id => document.getElementById(id);
const form=$('form'), q=$('q'), go=$('go'), stop=$('stop');
const ANSI=/\x1b\[[0-9;?]*[A-Za-z]/g;
const GROUPS=[['Answerable',['What is the seed lexicon?','What is forcesplit?','How does SentencePiece prune its lexicon?']],
  ['Should abstain',['Who won the 2018 FIFA World Cup?','What is the capital of France?']]];
const VERDICTS={
  'SUFFICIENT':['ok','Evidence is sufficient','The retrieved paragraphs contain enough information to answer.'],
  'NOT SUFFICIENT':['bad','Evidence is not sufficient','The pipeline will not answer from this context, or will retrieve again.'],
  'INCOMPLETE':['warn','Evidence is incomplete','Only part of the question is covered; another retrieval round may follow.']};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let ctl=null,timer=null,t0=0,raw='';

let evSig='';const expanded=new Set(),hist=[];
GROUPS.forEach(([label,list])=>{const r=document.createElement('div');r.className='row';r.innerHTML='<span>'+label+'</span>';
  list.forEach(t=>{const bt=document.createElement('button');bt.type='button';bt.className='chip';bt.textContent=t;
    bt.onclick=()=>{if(!ctl){q.value=t;q.focus();}};r.appendChild(bt);});$('chips').appendChild(r);});
function pushHist(query,S){hist.unshift({q:query,v:S.verdict,ok:S.exit===0});hist.splice(6);
  const h=$('hist');h.innerHTML='<span>Recent</span>';
  hist.forEach(x=>{const v=x.v&&VERDICTS[x.v.toUpperCase()];const bt=document.createElement('button');bt.type='button';bt.className='chip';
    bt.innerHTML='<i class="dot '+(v?v[0]:(x.ok?'':'bad'))+'"></i>'+esc(x.q);bt.onclick=()=>{if(!ctl){q.value=x.q;q.focus();}};h.appendChild(bt);});}
const evBox=$('evidence');
function toggle(card){if(!card)return;const k=card.dataset.k,o=!card.classList.contains('open');card.classList.toggle('open',o);
  card.setAttribute('aria-expanded',o);o?expanded.add(k):expanded.delete(k);}
evBox.addEventListener('click',e=>toggle(e.target.closest('.ev')));
evBox.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();toggle(e.target.closest('.ev'));}});
$('copy').addEventListener('click',async()=>{try{await navigator.clipboard.writeText($('answer').textContent);$('copy').textContent='Copied';}
  catch(_){$('copy').textContent='Copy failed';}setTimeout(()=>$('copy').textContent='Copy answer',1500);});

function parse(text){
  const S={cached:null,rounds:[],stage:0,verdict:null,tCheck:null,tAns:null,answer:null,exit:null,total:null};
  let round=null,item=null,mode='';
  for(const line0 of text.replace(ANSI,'').replace(/\r\n/g,'\n').split('\n')){
    const line=line0.split('\r').filter(Boolean).pop()||'';
    let m;
    if(m=line.match(/^Retrieval round (\d+):\s*(.*)/)){round={n:m[1],info:m[2],items:[]};S.rounds.push(round);item=null;mode='ev';S.stage=Math.max(S.stage,1);}
    else if((m=line.match(/^#(\d+)\s+paper=(\S+)\s+para_id=(\S+)\s+section='(.*)'\s+score=([\d.]+)\s*\(dense=([\d.]+),\s*bm25=([\d.]+)\)/))&&round){
      item={rank:m[1],paper:m[2],para:m[3],section:m[4],score:+m[5],dense:m[6],bm25:m[7],text:''};round.items.push(item);mode='item';}
    else if(/^\[replayed from saved run/.test(line)){S.cached=line;}
    else if(m=line.match(/^\[process exited with code (\d+) after ([\d.]+)s\]/)){S.exit=+m[1];S.total=m[2];mode='';}
    else if(/^Checking context sufficiency/.test(line)){S.stage=2;mode='';}
    else if(m=line.match(/^Gemini classification completed in ([\d.]+)s/)){S.tCheck=m[1];}
    else if(m=line.match(/^Classifier state:\s*(.+?)\s*$/)){S.verdict=m[1];mode='';}
    else if(/^Generating an evidence-grounded answer/.test(line)){S.stage=3;mode='';}
    else if(m=line.match(/^Gemini answer completed in ([\d.]+)s/)){S.tAns=m[1];}
    else if(/^Answer:/.test(line)){S.answer=line.replace(/^Answer:\s*/,'');mode='ans';}
    else if(mode==='item'&&/^\s+\S/.test(line)){item.text+=(item.text?' ':'')+line.trim();}
    else if(mode==='ans'){S.answer+='\n'+line;}
  }
  if(S.answer!==null)S.answer=S.answer.trim();
  return S;
}

function failHint(r){
  if(/503|UNAVAILABLE|high demand/i.test(r))return 'Gemini is overloaded right now (503). This is on Google\u2019s side, not a bug in the pipeline. Try again in a minute, or set a lighter GEMINI_MODEL in .env.';
  if(/429|RESOURCE_EXHAUSTED|quota/i.test(r))return 'Gemini rate limit or quota reached (429). Wait a minute, or check your quota in Google AI Studio.';
  if(/API key|API_KEY|PERMISSION_DENIED|UNAUTHENTICATED/i.test(r))return 'Gemini rejected the API key. Check GEMINI_API_KEY in .env.';
  return 'The pipeline failed. Open the raw log below for the error.';
}
function render(S,running){
  const v=S.verdict&&VERDICTS[S.verdict.toUpperCase()];
  const done=S.exit!==null, ok=S.exit===0;
  const st=(i)=>{ // 0 retrieve, 1 check, 2 answer
    if(i===0)return S.stage>=2||done?'done':(running?'active':'');
    if(i===1)return S.verdict?(v?v[0]:'done'):(S.stage===2&&running?'active':(done&&S.stage>=2?'done':''));
    return S.answer!==null&&done&&ok?'done':(S.stage===3&&running?'active':(done&&!ok?'bad':''));};
  const labels=[['Retrieve',S.rounds.length?S.rounds.length+' round'+(S.rounds.length>1?'s':''):'hybrid dense + BM25'],
    ['Check sufficiency',S.verdict||(S.tCheck?S.tCheck+'s':'is it enough?')],
    ['Answer',S.tAns?S.tAns+'s':'cited or abstain']];
  $('track').innerHTML=labels.map((l,i)=>`<div class="stg ${st(i)}"><div class="node">${st(i)==='done'||st(i)==='ok'?'✓':st(i)==='bad'?'✕':i+1}</div><b>${l[0]}</b><small>${esc(l[1])}</small></div>`).join('');
  const vb=$('verdict');
  vb.className='verdict'+(v?' '+v[0]:'');vb.innerHTML=v?`${esc(v[1])}<small>${esc(v[2])}</small>`:'';
  const a=$('answer');
  if(S.answer){a.className='answer';a.textContent=S.answer;}
  else if(running){a.className='answer empty';a.textContent=S.stage===3?'Writing the answer…':S.stage===2?'Checking whether the evidence is enough…':'Retrieving evidence…';}
  else if(done&&!ok){a.className='answer empty';a.textContent=failHint(raw);}
  const meta=[];if(S.cached){const oc=S.cached.match(/originally ([\d.]+)s/);meta.push('Saved result (original run '+(oc?oc[1]:'?')+'s)');}else if(S.total)meta.push('Total '+S.total+'s');if(S.tCheck)meta.push('Check '+S.tCheck+'s');if(S.tAns)meta.push('Answer '+S.tAns+'s');
  if(running&&S.exit===null)meta.unshift('Elapsed '+Math.floor((performance.now()-t0)/1000)+'s');$('meta').textContent=meta.join('   ');
  const n=S.rounds.reduce((t,r)=>t+r.items.length,0);
  $('evcount').textContent=n?n+' paragraphs':'';
  $('copy').hidden=!S.answer;
  const sig=JSON.stringify(S.rounds)+(running&&!n);
  if(sig!==evSig){evSig=sig;
    if(n){const max=Math.max(1,...S.rounds.flatMap(r=>r.items.map(i=>i.score)));
      evBox.innerHTML=S.rounds.map(r=>`<div class="round">Round ${esc(r.n)}: ${esc(r.info)}</div>`+r.items.map(i=>{const k=i.paper+'/'+i.para,o=expanded.has(k);
        return `<div class="ev${o?' open':''}" data-k="${esc(k)}" tabindex="0" role="button" aria-expanded="${o}">
        <div class="top"><span class="sec"><span class="rk">${esc(i.rank)}</span>${esc(i.section)}</span><span class="sc">${i.score.toFixed(3)}</span></div>
        <div class="ids">paper ${esc(i.paper)} · paragraph ${esc(i.para)}</div>
        <div class="pills"><span class="pill">dense ${esc(i.dense)}</span><span class="pill">BM25 ${esc(i.bm25)}</span></div>
        <div class="bars"><i style="width:${(i.score/max*100).toFixed(0)}%"></i></div><p>${esc(i.text)}</p><span class="more"></span></div>`}).join('')).join('');}
    else evBox.innerHTML=running?'<div class="sk"></div>'.repeat(3):'<div class="empty">Paragraphs the pipeline selects will appear here, ranked by hybrid score.</div>';}
}

function update(running){render(parse(raw),running);const r=$('raw');const stick=r.scrollHeight-r.scrollTop-r.clientHeight<40;r.textContent=raw.replace(ANSI,'');if(stick)r.scrollTop=r.scrollHeight;}

form.addEventListener('submit',async e=>{
  e.preventDefault();
  const query=q.value.trim();
  if(!query||ctl){if(!query)q.focus();return;}
  raw='$ python main.py --split test --query '+JSON.stringify(query)+'\n';
  $('answer').className='answer empty';$('answer').textContent='Starting…';expanded.clear();evSig='';
  ctl=new AbortController();go.disabled=true;q.readOnly=true;stop.hidden=false;
  t0=performance.now();update(true);
  timer=setInterval(()=>update(true),500);
  try{
    const res=await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query,use_cache:$('cache').checked}),signal:ctl.signal});
    if(!res.ok)throw new Error(await res.text());
    const rd=res.body.getReader(),dec=new TextDecoder();
    for(;;){const{done,value}=await rd.read();if(done)break;raw+=dec.decode(value,{stream:true});update(true);}
  }catch(err){
    raw+='\n'+(err.name==='AbortError'?'^C stopped':(err.message||'Could not reach dashboard.py.'))+'\n';
    if(err.name!=='AbortError'){raw+='[process exited with code 1 after 0.0s]\n';}
  }finally{
    clearInterval(timer);ctl=null;pushHist(query,parse(raw));go.disabled=false;q.readOnly=false;stop.hidden=true;update(false);q.focus();
  }
});
stop.addEventListener('click',()=>{if(ctl)ctl.abort();});
update(false);
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--warm", nargs="+", metavar="QUESTION",
                        help="run these questions now and save the results, then exit (do this before a demo)")
    args = parser.parse_args()

    if not MAIN.exists():
        sys.exit("main.py not found next to dashboard.py (looked in %s)" % ROOT)

    if args.warm:
        for question in args.warm:
            t = time.perf_counter()
            done = subprocess.run(build_command(question), cwd=str(ROOT), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace")
            ok = done.returncode == 0
            if ok:
                cache_put(cache_key(question), done.stdout + done.stderr, time.perf_counter() - t)
            print("%s  %s  (%.0fs)" % ("saved " if ok else "FAILED", question, time.perf_counter() - t))
        return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print("Dashboard running at http://%s:%d  (Ctrl+C to stop)" % (args.host, args.port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with _lock:
            if _current is not None and _current.poll() is None:
                _current.kill()
        server.server_close()


if __name__ == "__main__":
    main()
