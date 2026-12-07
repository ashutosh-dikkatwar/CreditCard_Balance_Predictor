"""
Prediction Studio - Flask app for the Keras model saved in ANN_Reg.pkl
Runs on Vercel WITHOUT TensorFlow: the weights are read from the pickle and
the small network (9 -> 10 -> 12 -> 1) is evaluated with NumPy.

Put ANN_Reg.pkl in the same folder as this file.
"""
import io, json, os, pickle, re, zipfile
import numpy as np
from flask import Flask, Response, jsonify, request

# =====================================================================
# 1) EDIT THIS SECTION  (your model expects exactly 9 inputs, in this order)
# =====================================================================
APP_TITLE = "Prediction Studio"
APP_SUBTITLE = "Enter your values and the model will estimate the result."

# type "number": min / max / default / step / unit      type "select": options
# min/max are the range your training data covered (used for sliders + warnings)
FEATURES = [
    {"key": "f1", "label": "Feature 1", "hint": "Replace with a real name", "min": 0, "max": 100, "default": 50, "step": 1, "unit": ""},
    {"key": "f2", "label": "Feature 2", "hint": "", "min": 0, "max": 100, "default": 50, "step": 1, "unit": ""},
    {"key": "f3", "label": "Feature 3", "hint": "", "min": 0, "max": 100, "default": 50, "step": 1, "unit": ""},
    {"key": "f4", "label": "Feature 4", "hint": "", "min": 0, "max": 100, "default": 50, "step": 1, "unit": ""},
    {"key": "f5", "label": "Feature 5", "hint": "", "min": 0, "max": 100, "default": 50, "step": 1, "unit": ""},
    {"key": "f6", "label": "Feature 6", "hint": "", "min": 0, "max": 100, "default": 50, "step": 1, "unit": ""},
    {"key": "f7", "label": "Feature 7", "hint": "", "min": 0, "max": 100, "default": 50, "step": 1, "unit": ""},
    {"key": "f8", "label": "Feature 8", "hint": "", "min": 0, "max": 100, "default": 50, "step": 1, "unit": ""},
    # Example of a yes/no (encoded) input:
    # {"key": "f9", "label": "Has garage", "type": "select", "default": 0,
    #  "options": [{"label": "No", "value": 0}, {"label": "Yes", "value": 1}]},
    {"key": "f9", "label": "Feature 9", "hint": "", "min": 0, "max": 100, "default": 50, "step": 1, "unit": ""},
]

# What the model predicts
TARGET = {
    "name": "Predicted value",   # e.g. "House price"
    "unit": "",                  # e.g. "$", "kg", "%"
    "unit_before": False,        # True -> "$ 120.50", False -> "120.50 kg"
    "decimals": 2,
    "low": None,                 # typical lower value of your target (optional)
    "high": None,                # typical upper value of your target (optional)
}

# If you scaled inputs while training (StandardScaler), paste its values here:
#   X_MEAN = scaler.mean_.tolist()    X_SCALE = scaler.scale_.tolist()
# If you scaled the target too: Y_MEAN / Y_SCALE.  Leave None if you did not.
X_MEAN = None
X_SCALE = None
Y_MEAN = None
Y_SCALE = None
# =====================================================================

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE, "ANN_Reg.pkl")
app = Flask(__name__)


# ---------- safe model loading (no keras / tensorflow needed) ----------
class _KerasStub:
    @staticmethod
    def _unpickle_model(buf):
        return buf


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "builtins" and name == "getattr":
            return getattr
        if module.startswith("keras") and name == "Sequential":
            return _KerasStub
        if module in ("_io", "io") and name == "BytesIO":
            return io.BytesIO
        raise pickle.UnpicklingError(f"Blocked unexpected object: {module}.{name}")


def _natural_key(name):
    m = re.search(r"_(\d+)$", name)
    return int(m.group(1)) if m else 0


def load_network(path):
    with open(path, "rb") as fh:
        buf = _SafeUnpickler(fh).load()
    z = zipfile.ZipFile(io.BytesIO(buf.getvalue()))
    cfg = json.loads(z.read("config.json"))
    dense = [l["config"] for l in cfg["config"]["layers"] if l["class_name"] == "Dense"]
    acts = [d.get("activation", "linear") for d in dense]
    cfg_names = [d["name"] for d in dense]

    import h5py  # imported here so the app can still show a clear error
    layers = []

    def has_weights(g, n):
        return n in g and "vars" in g[n] and "0" in g[n]["vars"]

    with h5py.File(io.BytesIO(z.read("model.weights.h5")), "r") as f:
        grp = f["layers"]
        if all(has_weights(grp, n) for n in cfg_names):
            names = cfg_names                      # saved under the layer names
        else:                                      # saved as dense, dense_1, ...
            names = sorted((k for k in grp.keys() if has_weights(grp, k)), key=_natural_key)
        for n in names:
            v = grp[n]["vars"]
            layers.append((np.array(v["0"], dtype=np.float64),
                           np.array(v["1"], dtype=np.float64)))
    if len(layers) != len(acts):
        raise ValueError("Could not match weights to layers")
    return [(w, b, a) for (w, b), a in zip(layers, acts)]


_ACT = {
    "relu": lambda x: np.maximum(x, 0),
    "linear": lambda x: x,
    "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
    "tanh": np.tanh,
    "softplus": lambda x: np.log1p(np.exp(x)),
}

try:
    NET = load_network(MODEL_FILE)
    N_IN = NET[0][0].shape[0]
    LOAD_ERROR = None
except Exception as exc:  # shown on the page instead of crashing
    NET, N_IN, LOAD_ERROR = None, len(FEATURES), f"{type(exc).__name__}: {exc}"


def forward(x):
    x = np.asarray(x, dtype=np.float64)
    if X_MEAN is not None and X_SCALE is not None:
        x = (x - np.array(X_MEAN)) / np.array(X_SCALE)
    for w, b, act in NET:
        x = _ACT[act](x @ w + b)
    y = float(np.ravel(x)[0])
    if Y_MEAN is not None and Y_SCALE is not None:
        y = y * float(np.ravel(Y_SCALE)[0]) + float(np.ravel(Y_MEAN)[0])
    return y


# ---------- plain-language explanation ----------
def fmt(v):
    s = f"{v:,.{TARGET['decimals']}f}"
    u = TARGET["unit"]
    if not u:
        return s
    return f"{u}{s}" if TARGET["unit_before"] else f"{s} {u}"


def explain(values, pred):
    base_vals = [f["default"] for f in FEATURES]
    drivers = []
    for i, f in enumerate(FEATURES):
        alt = list(values)
        alt[i] = base_vals[i]
        drivers.append({"label": f["label"], "delta": pred - forward(alt),
                        "value": values[i]})
    drivers.sort(key=lambda d: abs(d["delta"]), reverse=True)

    lines = [f"Based on the {len(values)} values you entered, the model's estimate "
             f"for {TARGET['name'].lower()} is about {fmt(pred)}."]

    lo, hi = TARGET["low"], TARGET["high"]
    if lo is not None and hi is not None and hi > lo:
        if pred < lo:
            lines.append("That is lower than what is usual for this kind of data.")
        elif pred > hi:
            lines.append("That is higher than what is usual for this kind of data.")
        else:
            pos = (pred - lo) / (hi - lo)
            where = "toward the lower end" if pos < .33 else "toward the upper end" if pos > .66 else "around the middle"
            lines.append(f"That sits {where} of the usual range ({fmt(lo)} to {fmt(hi)}).")

    top = [d for d in drivers if abs(d["delta"]) > 1e-9][:3]
    for d in top:
        way = "pushed the result up" if d["delta"] > 0 else "pulled the result down"
        lines.append(f"{d['label']} ({d['value']:g}) {way} by about {fmt(abs(d['delta']))} "
                     f"compared with its starting value.")
    if not top:
        lines.append("Your inputs match the starting values, so no single input stands out.")

    warnings = []
    for f, v in zip(FEATURES, values):
        if f.get("type") != "select" and not (f["min"] <= v <= f["max"]):
            warnings.append(f"{f['label']} is outside the range the model was built around "
                            f"({f['min']:g} to {f['max']:g}), so treat this estimate with care.")
    return " ".join(lines[:2]), lines[2:], drivers, warnings


# ---------- routes ----------
@app.get("/health")
def health():
    return jsonify(ok=NET is not None, error=LOAD_ERROR, inputs=N_IN)


@app.post("/api/predict")
def predict():
    if NET is None:
        return jsonify(error=f"Model could not be loaded. {LOAD_ERROR}"), 500
    body = request.get_json(silent=True) or {}
    raw = body.get("values")
    if isinstance(raw, dict):
        raw = [raw.get(f["key"]) for f in FEATURES]
    try:
        values = [float(v) for v in raw]
        assert len(values) == N_IN and all(np.isfinite(values))
    except Exception:
        return jsonify(error=f"Please send {N_IN} numeric values."), 400
    pred = forward(values)
    headline, details, drivers, warnings = explain(values, pred)
    return jsonify(prediction=pred, text=fmt(pred), headline=headline,
                   details=details, warnings=warnings,
                   drivers=drivers[:6])


@app.get("/")
def home():
    cfg = {"title": APP_TITLE, "subtitle": APP_SUBTITLE, "features": FEATURES,
           "target": TARGET, "error": LOAD_ERROR, "mismatch": N_IN != len(FEATURES)}
    return Response(PAGE.replace("__CFG__", json.dumps(cfg)), mimetype="text/html")


PAGE = r"""<!doctype html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prediction Studio</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700&family=Instrument+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<script>
(function(){var m=localStorage.getItem('ps-mode')||'auto';
var d=m==='dark'||(m==='auto'&&matchMedia('(prefers-color-scheme:dark)').matches);
document.documentElement.dataset.theme=d?'dark':'light';})();
</script>
<style>
:root{--bg:#e9f1ee;--panel:#fbfdfc;--sunk:#e1ebe7;--ink:#1d2842;--mute:#5d6b80;--line:#cfdcd6;
--iris:#7b6cf0;--iris-soft:#e4e0ff;--melon:#ff7f6e;--melon-soft:#ffe1dc;--mint:#36c9a0;--mint-soft:#d3f5ea;--r:18px}
[data-theme=dark]{--bg:#15162a;--panel:#1e1f3a;--sunk:#272949;--ink:#ecebfb;--mute:#a2a5c7;--line:#34375c;
--iris:#a99dff;--iris-soft:#34306b;--melon:#ff9b8c;--melon-soft:#4a2e3b;--mint:#58dcb7;--mint-soft:#1f4a49}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:400 16px/1.55 'Instrument Sans',system-ui,sans-serif;transition:background .3s,color .3s}
h1,h2,.big{font-family:'Bricolage Grotesque','Instrument Sans',system-ui,sans-serif;letter-spacing:-.02em}
.wrap{max-width:1120px;margin:0 auto;padding:28px 20px 60px}
header{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:26px}
h1{font-size:clamp(1.8rem,4vw,2.6rem);margin:0;line-height:1.1}
.sub{color:var(--mute);margin:6px 0 0;max-width:46ch}
.seg{display:inline-flex;background:var(--sunk);border-radius:99px;padding:4px}
.seg button{border:0;background:none;color:var(--mute);font-weight:500;font-size:.9rem;font-family:inherit;padding:7px 14px;border-radius:99px;cursor:pointer}
.seg button[aria-pressed=true]{background:var(--panel);color:var(--ink);box-shadow:0 1px 4px #0002}
.grid{display:grid;grid-template-columns:1.25fr 1fr;gap:22px;align-items:start}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:22px}
.card h2{font-size:1.15rem;margin:0 0 14px}
.fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:18px 22px}
.f label{display:flex;justify-content:space-between;font-weight:600;font-size:.93rem}
.f small{display:block;color:var(--mute);font-size:.8rem;min-height:1.1em}
.row{display:flex;gap:10px;align-items:center;margin-top:6px}
input[type=number],select{width:92px;font:inherit;color:var(--ink);background:var(--sunk);border:1.5px solid transparent;border-radius:10px;padding:7px 9px}
select{width:100%}
input[type=range]{flex:1;accent-color:var(--iris);min-width:0}
:focus-visible{outline:3px solid var(--iris);outline-offset:2px}
input:focus,select:focus{border-color:var(--iris)}
.bar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:22px;padding-top:18px;border-top:1px solid var(--line)}
.btn{font-weight:600;font-size:.95rem;font-family:inherit;border:0;border-radius:12px;padding:11px 20px;cursor:pointer;background:var(--iris);color:#fff;transition:transform .15s}
[data-theme=dark] .btn{color:#18123f}
.btn:active{transform:scale(.97)}
.btn.ghost{background:var(--sunk);color:var(--ink)}
.sw{display:flex;align-items:center;gap:8px;margin-left:auto;font-size:.9rem;color:var(--mute);cursor:pointer}
.sticky{position:sticky;top:18px;display:grid;gap:18px}
.big{font-size:clamp(2.4rem,6vw,3.6rem);font-weight:700;line-height:1;margin:4px 0 12px;color:var(--iris);word-break:break-word}
.lab{color:var(--mute);font-size:.9rem}
.story{margin:0 0 14px;font-size:1.02rem}
.story.empty{color:var(--mute)}
.ruler{display:none;margin:18px 0 8px}
.track{position:relative;height:12px;background:var(--sunk);border-radius:9px}
.zone{position:absolute;top:0;bottom:0;background:var(--mint-soft);border:1.5px solid var(--mint);border-radius:9px}
.pin{position:absolute;top:-7px;width:6px;height:26px;margin-left:-3px;border-radius:4px;background:var(--melon);transition:left .6s cubic-bezier(.2,.9,.3,1)}
.ends{display:flex;justify-content:space-between;font-size:.78rem;color:var(--mute);margin-top:6px}
.drv{list-style:none;margin:0;padding:0;display:grid;gap:9px}
.drv li{display:grid;grid-template-columns:110px 1fr 74px;gap:8px;align-items:center;font-size:.85rem}
.drv .n{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dt{position:relative;height:10px;background:var(--sunk);border-radius:6px}
.dt::after{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:var(--mute)}
.db{position:absolute;top:0;bottom:0;border-radius:6px;transition:width .5s}
.db.up{left:50%;background:var(--iris)}.db.dn{right:50%;background:var(--melon)}
.drv .v{text-align:right;color:var(--mute)}
.warn{background:var(--melon-soft);border-radius:12px;padding:10px 14px;margin:0 0 10px;font-size:.88rem}
.hist{list-style:none;margin:0;padding:0;display:grid;gap:8px}
.hist button{width:100%;text-align:left;border:1px solid var(--line);background:none;color:var(--ink);font:inherit;border-radius:12px;padding:9px 12px;cursor:pointer;display:flex;justify-content:space-between;gap:8px}
.hist button:hover{border-color:var(--iris)}
.hist span:last-child{color:var(--mute);font-size:.82rem}
.err{background:var(--melon-soft);border:1px solid var(--melon);padding:14px 18px;border-radius:14px;margin-bottom:18px}
.toast{position:fixed;bottom:22px;left:50%;transform:translate(-50%,80px);background:var(--ink);color:var(--bg);padding:10px 18px;border-radius:12px;transition:transform .3s;font-size:.9rem}
.toast.on{transform:translate(-50%,0)}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
</head>
<body>
<div class="wrap">
<header>
  <div><h1 id="title"></h1><p class="sub" id="sub"></p></div>
  <div class="seg" role="group" aria-label="Colour theme">
    <button data-m="light" aria-pressed="false">Light</button>
    <button data-m="auto" aria-pressed="true">Auto</button>
    <button data-m="dark" aria-pressed="false">Dark</button>
  </div>
</header>
<div id="alerts"></div>
<div class="grid">
  <section class="card" aria-label="Inputs">
    <h2>Your inputs</h2>
    <div class="fields" id="fields"></div>
    <div class="bar">
      <button class="btn" id="go">Get prediction</button>
      <button class="btn ghost" id="sample">Try random values</button>
      <button class="btn ghost" id="reset">Reset</button>
      <label class="sw"><input type="checkbox" id="live" checked> Update as I move sliders</label>
    </div>
  </section>
  <div class="sticky">
    <section class="card" aria-live="polite">
      <div class="lab" id="tname"></div>
      <div class="big" id="val">&ndash;</div>
      <p class="story empty" id="story">Adjust the inputs and your result will appear here in plain words.</p>
      <div class="ruler" id="ruler">
        <div class="track"><div class="zone" id="zone"></div><div class="pin" id="pin"></div></div>
        <div class="ends"><span id="e1"></span><span>Usual range in green</span><span id="e2"></span></div>
      </div>
      <div id="warns"></div>
    </section>
    <section class="card" id="whyCard" hidden>
      <h2>What shaped this result</h2>
      <ul class="drv" id="drv"></ul>
      <p class="lab" style="margin:12px 0 0">Each bar shows how much that input moved the result away from its starting value.</p>
    </section>
    <section class="card" id="histCard" hidden>
      <h2>Recent predictions</h2>
      <ul class="hist" id="hist"></ul>
      <div class="bar" style="margin-top:14px;padding-top:14px">
        <button class="btn ghost" id="csv">Download CSV</button>
        <button class="btn ghost" id="clear">Clear</button>
      </div>
    </section>
  </div>
</div>
</div>
<div class="toast" id="toast" role="status"></div>
<script>
const C=__CFG__, $=s=>document.querySelector(s), T=C.target;
document.title=C.title; $('#title').textContent=C.title; $('#sub').textContent=C.subtitle; $('#tname').textContent=T.name;
if(C.error||C.mismatch){const d=document.createElement('div');d.className='err';
 d.textContent=C.error?('The model could not be loaded: '+C.error):'The number of FEATURES in app.py does not match the model inputs.';$('#alerts').append(d)}
const toast=m=>{const t=$('#toast');t.textContent=m;t.classList.add('on');setTimeout(()=>t.classList.remove('on'),2200)};

/* theme */
const root=document.documentElement, mq=matchMedia('(prefers-color-scheme:dark)');
function setMode(m){localStorage.setItem('ps-mode',m);
 root.dataset.theme=(m==='dark'||(m==='auto'&&mq.matches))?'dark':'light';
 document.querySelectorAll('.seg button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.m===m))}
document.querySelectorAll('.seg button').forEach(b=>b.onclick=()=>setMode(b.dataset.m));
mq.onchange=()=>setMode(localStorage.getItem('ps-mode')||'auto'); setMode(localStorage.getItem('ps-mode')||'auto');

/* form */
const ins=[];
C.features.forEach((f,i)=>{
 const w=document.createElement('div');w.className='f';const id='f'+i;
 w.innerHTML=`<label for="${id}"><span></span><span class="u"></span></label><small></small><div class="row"></div>`;
 w.querySelector('span').textContent=f.label; w.querySelector('.u').textContent=f.unit||'';
 w.querySelector('small').textContent=f.hint||''; const row=w.querySelector('.row');
 let el;
 if(f.type==='select'){el=document.createElement('select');
  f.options.forEach(o=>{const op=document.createElement('option');op.value=o.value;op.textContent=o.label;el.append(op)});
  el.value=f.default}
 else{el=document.createElement('input');el.type='number';Object.assign(el,{min:f.min,max:f.max,step:f.step||'any',value:f.default});
  const r=document.createElement('input');r.type='range';Object.assign(r,{min:f.min,max:f.max,step:f.step||'any',value:f.default});
  r.setAttribute('aria-label',f.label+' slider');
  r.oninput=()=>{el.value=r.value;trigger()};el.oninput=()=>{r.value=el.value;trigger()};el.r=r;row.append(r)}
 el.id=id; if(f.type==='select')el.onchange=trigger; row.prepend(el); ins.push(el); $('#fields').append(w)});
const vals=()=>ins.map(e=>parseFloat(e.value));
const setVals=a=>a.forEach((v,i)=>{ins[i].value=v;if(ins[i].r)ins[i].r.value=v});
let timer; const trigger=()=>{if($('#live').checked){clearTimeout(timer);timer=setTimeout(run,220)}};

/* predict */
let last=null;
async function run(){
 const v=vals(); if(v.some(isNaN)){toast('Fill in every field with a number');return}
 try{const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({values:v})});
  const d=await r.json(); if(!r.ok){toast(d.error||'Prediction failed');return}
  show(d,v)}catch(e){toast('Could not reach the server')}}
function show(d,v){
 last=d; $('#val').textContent=d.text; const s=$('#story');s.classList.remove('empty');
 s.style.whiteSpace='pre-line'; s.textContent=[d.headline,...d.details].join('\n\n');
 const w=$('#warns'); w.replaceChildren(...d.warnings.map(t=>{const p=document.createElement('p');p.className='warn';p.textContent=t;return p}));
 if(T.low!=null&&T.high!=null){const sp=T.high-T.low,a=T.low-sp*.5,b=T.high+sp*.5,pc=x=>Math.max(0,Math.min(100,(x-a)/(b-a)*100));
  $('#ruler').style.display='block';$('#zone').style.left=pc(T.low)+'%';$('#zone').style.width=(pc(T.high)-pc(T.low))+'%';
  $('#pin').style.left=pc(d.prediction)+'%';$('#e1').textContent=a.toFixed(T.decimals);$('#e2').textContent=b.toFixed(T.decimals)}
 const mx=Math.max(...d.drivers.map(x=>Math.abs(x.delta)),1e-9);
 $('#drv').replaceChildren(...d.drivers.map(x=>{const li=document.createElement('li');
  li.innerHTML='<span class="n"></span><div class="dt"><div class="db"></div></div><span class="v"></span>';
  li.querySelector('.n').textContent=x.label;li.querySelector('.n').title=x.label;
  const b=li.querySelector('.db');b.classList.add(x.delta>=0?'up':'dn');b.style.width=(Math.abs(x.delta)/mx*50)+'%';
  li.querySelector('.v').textContent=(x.delta>=0?'+':'-')+Math.abs(x.delta).toFixed(T.decimals);return li}));
 $('#whyCard').hidden=false; save(d,v)}

/* history */
let H=[];try{H=JSON.parse(localStorage.getItem('ps-hist')||'[]')}catch(e){}
function save(d,v){if(H[0]&&JSON.stringify(H[0].v)===JSON.stringify(v))return;
 H.unshift({v,t:d.text,p:d.prediction,at:new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})});H=H.slice(0,8);
 try{localStorage.setItem('ps-hist',JSON.stringify(H))}catch(e){}drawH()}
function drawH(){$('#histCard').hidden=!H.length;
 $('#hist').replaceChildren(...H.map(h=>{const li=document.createElement('li'),b=document.createElement('button');
  b.innerHTML='<span></span><span></span>';b.children[0].textContent=h.t;b.children[1].textContent=h.at+' - tap to reload';
  b.onclick=()=>{setVals(h.v);run()};li.append(b);return li}))}
$('#clear').onclick=()=>{H=[];localStorage.removeItem('ps-hist');drawH()};
$('#csv').onclick=()=>{const head=[...C.features.map(f=>f.label),'Prediction'].join(',');
 const rows=H.map(h=>[...h.v,h.p].join(','));const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([[head,...rows].join('\n')],{type:'text/csv'}));a.download='predictions.csv';a.click()};

/* actions */
$('#go').onclick=run;
$('#reset').onclick=()=>{setVals(C.features.map(f=>f.default));toast('Back to starting values');run()};
$('#sample').onclick=()=>{setVals(C.features.map(f=>{if(f.type==='select')return f.options[Math.floor(Math.random()*f.options.length)].value;
 const x=f.min+Math.random()*(f.max-f.min),s=f.step||0.01;return +(Math.round(x/s)*s).toFixed(4)}));run()};
drawH();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(debug=True)
