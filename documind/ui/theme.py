"""The look of the Streamlit front end: a dark sidebar, a warm paper page, one lime accent, thin lines, small monospace caps for every label,
a big tight title, a results table with confidence bars, a ring with the confidence, mono tabs. One CSS and small HTML pieces.

Pure strings, no Streamlit import. Everything the person typed (names, file names, texts) goes through html.escape before it is put in a piece of HTML.
Fonts: Inter Tight + JetBrains Mono are loaded from Google Fonts when the computer is online; offline the system fonts below are used (nothing breaks).
The only motion is short fades, a spinner and the count-up of the numbers (CSS only, no script); `prefers-reduced-motion` switches it off.
"""
from __future__ import annotations

from html import escape

# solid colours (charts, bars); the badges use TYPE_TINT = (background, text)
TYPE_COLOR = {"invoice": "#9dbd00", "receipt": "#e0a42a", "cheque": "#3fa066", "contract": "#5f7fbf"}
TYPE_TINT = {"invoice": ("#eaf7a4", "#3c4700"), "receipt": ("#fbe9c0", "#7a5200"), "cheque": ("#d7efdc", "#1f6b3a"), "contract": ("#dbe4f3", "#2f4a7a")}
TYPE_ICON = {"invoice": "", "receipt": "", "cheque": "", "contract": ""}          # kept for compatibility: the badges no longer use pictograms
TYPE_LABEL = {"invoice": "Invoice", "receipt": "Receipt", "cheque": "Cheque", "contract": "Contract"}
ACCENT, ACCENT_DARK, GREEN, AMBER, BLUE = "#9dbd00", "#6b7f00", "#3fa066", "#e0a42a", "#5f7fbf"

CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Inter+Tight:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap");
:root{
  --paper:#f2f1ec; --card:#fff; --ink:#14150f; --muted:#6f7068; --faint:#9a9b92; --line:#e2e0d8; --line2:#d3d1c6;
  --lime:#d8f648; --lime-hi:#e3fb6c; --lime-soft:#eef4c8; --lime-ink:#5d6b00;
  --dark:#0f100d; --dark2:#1b1c18; --dark-line:#2a2b26; --dark-text:#e8e8e1; --dark-muted:#85867d;
  --ok:#7da300; --warn:#e0a42a; --bad:#d2553d;
  --sans:"Inter Tight","Inter","Segoe UI",system-ui,-apple-system,sans-serif;
  --mono:"JetBrains Mono","Geist Mono",ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace;
}
@property --n{syntax:'<integer>';inherits:false;initial-value:0}
@property --p{syntax:'<number>';inherits:false;initial-value:0}

/* ---------- page ---------- */
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--paper)!important;color:var(--ink);color-scheme:light}
.stApp,.stApp p,.stApp label,.stApp input,.stApp textarea,.stApp button,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp li,.stApp td,.stApp th,
[data-testid="stMarkdownContainer"],[data-baseweb="tab"]{font-family:var(--sans)}
[data-testid="stIconMaterial"],.material-icons,[class*="material-symbols"]{font-family:"Material Symbols Rounded","Material Icons"!important}
.stApp{font-size:14px;line-height:1.55}
.stApp p{font-size:14px}
header[data-testid="stHeader"]{background:transparent;height:58px}
[data-testid="stAppDeployButton"],.stDeployButton,#MainMenu,footer{display:none!important}
.block-container{max-width:1136px;margin:0 auto 0 0!important;padding:6.6rem 42px 4rem!important}
a{color:var(--ink);text-decoration:underline;text-underline-offset:3px}
hr{border-color:var(--line)!important;margin:1.4rem 0!important}
button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid var(--lime)!important;outline-offset:2px}
.stMarkdown h3,[data-testid="stMarkdownContainer"] h3{font-size:19px!important;font-weight:600!important;letter-spacing:-.4px;padding:.2rem 0 .4rem!important;color:var(--ink)}
.stMarkdown h4,[data-testid="stMarkdownContainer"] h4{font-size:17px!important;font-weight:600!important;letter-spacing:-.3px;padding:.2rem 0 .3rem!important;color:var(--ink)}
.stMarkdown h5,[data-testid="stMarkdownContainer"] h5{font-size:15px!important;font-weight:600!important;padding:.2rem 0 .3rem!important;color:var(--ink)}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:var(--muted)!important;font-size:12px!important;line-height:1.5}

/* ---------- motion ---------- */
@keyframes dm-up{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
@keyframes dm-in{from{opacity:0}to{opacity:1}}
@keyframes dm-spin{to{transform:rotate(360deg)}}
@keyframes dm-pop{0%{transform:scale(.7);opacity:0}100%{transform:scale(1);opacity:1}}
@keyframes dm-draw{to{stroke-dashoffset:0}}
@keyframes dm-count{from{--n:0}to{--n:var(--to)}}
@keyframes dm-ring{from{--p:0}to{--p:var(--to)}}
@keyframes dm-shimmer{0%{background-position:-400px 0}100%{background-position:400px 0}}
@keyframes dm-bar{0%{transform:translateX(-100%)}100%{transform:translateX(250%)}}
@keyframes dm-stepcyc{0%,24%{color:var(--ink);border-color:var(--ink)}30%,100%{color:var(--faint);border-color:var(--line)}}
.dm-up{animation:dm-up .45s cubic-bezier(.2,.7,.2,1) both}
.dm-d1{animation-delay:.06s}.dm-d2{animation-delay:.12s}.dm-d3{animation-delay:.18s}.dm-d4{animation-delay:.24s}

/* ---------- top bar (fixed under the Streamlit header) ---------- */
.dm-topbar{position:fixed;top:0;left:0;right:0;height:58px;background:var(--paper);border-bottom:1px solid var(--line);z-index:999980;display:flex;align-items:center;justify-content:space-between;
  padding:0 76px 0 72px;font-family:var(--mono);font-size:11px;letter-spacing:2px;text-transform:uppercase;color:var(--faint)}
.stApp:has(section[data-testid="stSidebar"]:is([aria-expanded="true"],[data-collapsed="false"])) .dm-topbar{left:248px;padding-left:42px}
.dm-topbar b{color:var(--ink);font-weight:600}.dm-topbar .sep{margin:0 12px;color:#c6c4ba}
.dm-pill-user{display:flex;align-items:center;gap:9px;border:1px solid var(--line);border-radius:999px;padding:5px 15px 5px 5px;background:#fff;font-family:var(--sans);font-size:12.5px;letter-spacing:0;text-transform:none;color:var(--muted)}
.dm-pill-user i{width:22px;height:22px;border-radius:50%;background:var(--ink);color:#fff;font-style:normal;font-size:10px;font-weight:700;display:grid;place-items:center}

/* ---------- titles ---------- */
.dm-step{display:flex;align-items:center;gap:12px;font-family:var(--mono);font-size:11px;letter-spacing:2.4px;color:var(--faint);text-transform:uppercase;margin:0 0 22px}
.dm-step b{background:var(--ink);color:#fff;border-radius:4px;padding:3px 7px;font-weight:600;letter-spacing:1px}
.dm-h1{font-size:54px!important;line-height:1.05!important;letter-spacing:-3px!important;font-weight:400!important;margin:0 0 22px!important;padding:0!important;color:var(--ink)!important}
.dm-h1 b{font-weight:700}
.dm-lead{color:var(--muted);font-size:16px;line-height:1.65;max-width:41rem;margin:0 0 34px}
.dm-muted{color:var(--muted)}
.dm-row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.dm-grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(190px,1fr))}
.dm-sect{display:flex;align-items:center;gap:12px;margin:38px 0 14px}
.dm-sect h2{font-size:21px!important;font-weight:600!important;letter-spacing:-.6px!important;margin:0!important;padding:0!important;color:var(--ink)}
.dm-sect.s h2{font-size:17px!important}
.dm-pill{font-family:var(--mono);font-size:10.5px;letter-spacing:1px;border:1px solid var(--line2);border-radius:999px;padding:3px 11px;color:var(--muted);background:#faf9f5}
.dm-note{display:flex;align-items:center;gap:12px;background:var(--lime-soft);border-left:3px solid #cfee2e;border-radius:3px;padding:15px 20px;margin:0 0 26px;font-size:14px}
.dm-note .tag{margin-left:auto;font-family:var(--mono);font-size:10.5px;letter-spacing:2px;color:var(--muted);text-transform:uppercase}
.dm-note .ic{font-family:var(--mono);color:var(--muted)}

/* ---------- panels, stat cards ---------- */
.dm-card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:22px 24px;min-width:0}
.dm-stat .lab,.dm-kpi .lab{font-family:var(--mono);font-size:10px;letter-spacing:2px;text-transform:uppercase;color:var(--faint);font-weight:500}
.dm-stat .val{font-size:30px;font-weight:600;letter-spacing:-1px;line-height:1.15;margin:8px 0 2px}
.dm-stat .ico,.dm-kpi .ico{display:none}
.dm-count{animation:dm-count 1s ease-out both;counter-reset:dmn var(--n)}
.dm-count::before{content:counter(dmn)}
.dm-count>i{display:none}
.dm-badge{display:inline-flex;align-items:center;gap:7px;padding:4px 12px;border-radius:999px;font-family:var(--mono);font-size:11px;font-weight:600;letter-spacing:1.6px;text-transform:uppercase}
.dm-badge::before{content:"";width:5px;height:5px;border-radius:50%;background:currentColor}
.dm-chip{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;font-size:12px;border:1px solid var(--line2);background:#faf9f5;color:var(--muted)}
.dm-chip.ok{color:#3c4700;background:var(--lime-soft);border-color:#dbe79b}
.dm-chip.warn{color:#7a5200;background:#fbe9c0;border-color:#f0d58f}
.dm-chip.bad{color:#8a2c1a;background:#fbe0d9;border-color:#f0bfb3}
.dm-avatar{display:grid;place-items:center;font-weight:700;color:var(--ink);background:var(--lime);flex:none;border-radius:50%}

/* ---------- selected document card ---------- */
.dm-rescard{display:flex;gap:26px;align-items:center;background:#fff;border:1px solid var(--line);border-radius:14px;padding:26px 30px}
.dm-ring{--c:var(--lime);width:92px;height:92px;border-radius:50%;display:grid;place-items:center;flex:none;animation:dm-ring 1.1s ease-out both;background:conic-gradient(var(--c) calc(var(--p)*1%),#eceadf 0)}
.dm-ring .in{width:calc(100% - 10px);height:calc(100% - 10px);border-radius:50%;background:#fff;display:grid;place-content:center;text-align:center}
.dm-ring b{font-size:26px;font-weight:500;letter-spacing:-1px;line-height:1}
.dm-ring small{font-family:var(--mono);font-size:8.5px;letter-spacing:2px;color:var(--faint);margin-top:4px}
.dm-fname{font-family:var(--mono);font-size:17px;font-weight:600;letter-spacing:-.3px;margin:12px 0 8px;overflow-wrap:anywhere}
.dm-meta{display:flex;flex-wrap:wrap;font-size:12.5px;color:var(--muted)}
.dm-meta span+span{border-left:1px solid var(--line2);margin-left:14px;padding-left:14px}
.dm-meta .dot{display:inline-block;width:5px;height:5px;border-radius:50%;background:var(--ok);margin-right:6px;position:relative;top:-1px}
.dm-meta .dot.w{background:var(--warn)}
.dm-ring-card-sm{display:flex;gap:1.1rem;align-items:center}

/* ---------- results table ---------- */
.dm-tablewrap{overflow-x:auto;margin:0 0 6px}
.dm-table{width:100%;border-collapse:collapse;border:0!important}
.dm-table th,.dm-table td{border-left:0!important;border-right:0!important;border-top:0!important}
.dm-table th{font-family:var(--mono);font-size:10px;letter-spacing:2px;color:var(--faint);font-weight:500;text-align:left;padding:14px 12px;border-bottom:1px solid var(--line)!important;background:transparent;text-transform:uppercase;white-space:nowrap}
.dm-table td{padding:19px 12px;border-bottom:1px solid var(--line)!important;font-family:var(--mono);font-size:12.5px;vertical-align:middle}
.dm-table th:first-child,.dm-table td:first-child{padding-left:0}
.dm-table td.t{font-size:11px;letter-spacing:1.5px;color:var(--muted);text-transform:uppercase}
.dm-table td.dim{color:var(--faint)}
.dm-table tr.sel td{background:var(--lime-soft)}
.dm-table tr.sel td:first-child{box-shadow:inset 3px 0 0 #cfee2e;padding-left:12px}
.dm-table th.r,.dm-table td.r{text-align:right}
.dm-conf{display:flex;align-items:center;gap:14px}
.dm-conf i{display:block;position:relative;width:66px;height:3px;background:#e0ddd2;border-radius:2px;overflow:hidden}
.dm-conf i b{position:absolute;left:0;top:0;bottom:0;width:calc(var(--w)*1%);background:#c4e21a}
.dm-status{display:inline-flex;align-items:center;gap:7px;font-size:10.5px;letter-spacing:1.5px;text-transform:uppercase}
.dm-status::before{content:"";width:5px;height:5px;border-radius:50%;background:var(--ok)}
.dm-status.check::before{background:var(--warn)}.dm-status.error::before{background:var(--bad)}.dm-status.error{color:var(--bad)}
.dm-ring-wrap{display:contents}

/* ---------- brand, sidebar pieces ---------- */
.dm-brand{display:flex;align-items:center;gap:13px;margin:4px 0 30px;color:#f3f3ec}
.dm-brand svg{flex:none}
.dm-brand .nm{font-size:22px;font-weight:300;letter-spacing:-.7px;line-height:1.05}.dm-brand .nm b{font-weight:600}
.dm-brand small{display:block;white-space:nowrap;font-family:var(--mono);font-size:8.5px;letter-spacing:1.7px;color:var(--dark-muted);margin-top:6px;text-transform:uppercase}
.dm-brand.paper{color:var(--ink)}.dm-brand.paper small{color:var(--faint)}
.dm-side-label{font-family:var(--mono);font-size:10px;letter-spacing:2.6px;color:#6c6d65;margin:30px 6px 10px;text-transform:uppercase}
.dm-models .m{display:flex;align-items:center;gap:13px;padding:8px 8px;font-size:14px;color:#dcddd5}
.dm-models .m i{width:6px;height:6px;border-radius:50%;background:var(--lime);flex:none}
.dm-models .m.off{color:#6c6d65}.dm-models .m.off i{background:transparent;border:1.5px solid #55564e;width:6px;height:6px}
.dm-models .m small{margin-left:auto;font-family:var(--mono);font-size:10px;color:#55564e}
.dm-key{font-size:13px;color:#a7a89f;margin:26px 6px 0}.dm-key div{display:flex;align-items:center;gap:12px;padding:5px 0}
.dm-key i{width:6px;height:6px;border-radius:50%;background:var(--lime)}.dm-key .o i{background:transparent;border:1.5px solid #55564e}.dm-key .o{color:#6c6d65}
.dm-sideline{border:0;border-top:1px solid var(--dark-line);margin:22px 0 18px}
.dm-side-user{display:flex;align-items:center;gap:12px;font-size:14px;color:#e8e8e1;margin:0 6px}
.dm-side-user .av{width:22px;height:22px;border-radius:50%;background:#f2f1ec;color:#14150f;font-size:10px;font-weight:700;display:grid;place-items:center;flex:none}
.dm-side-user small{display:block;font-family:var(--mono);font-size:9.5px;letter-spacing:1.2px;color:#6c6d65;text-transform:uppercase;margin-top:3px;overflow-wrap:anywhere}
.dm-conn{display:flex;align-items:center;gap:10px;font-family:var(--mono);font-size:10px;letter-spacing:1.4px;color:var(--dark-muted);text-transform:uppercase;margin:16px 6px 0;overflow-wrap:anywhere}
.dm-conn i{width:6px;height:6px;border-radius:50%;background:var(--lime);flex:none}
.dm-live{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--ok);margin-right:.45rem}

/* ---------- hero (sign-in page) ---------- */
.dm-hero .dm-lead{max-width:34rem;font-size:15px;margin-bottom:22px}
.dm-hero .dm-h1{font-size:46px!important}
.dm-feat{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 6px}
.dm-doc{position:relative;width:min(330px,100%);aspect-ratio:4/3;margin:24px 0 8px;border-radius:14px;padding:22px;overflow:hidden;background:#fff;border:1px solid var(--line);box-shadow:0 18px 40px -26px rgba(20,21,15,.35)}
.dm-doc .ln{height:7px;border-radius:4px;background:#ece9df;margin:10px 0}
.dm-doc .ln.s{width:55%}.dm-doc .ln.m{width:78%}.dm-doc .ln.t{height:12px;width:62%;background:#dcd9cc}
.dm-doc .bx{position:absolute;border:1.5px solid;border-radius:4px;font-family:var(--mono);font-size:8.5px;font-weight:600;letter-spacing:1px;color:var(--ink)}
.dm-doc .bx span{position:absolute;top:-14px;left:-1.5px;padding:0 6px;border-radius:3px;line-height:13px}
.dm-features{display:grid;grid-template-columns:repeat(3,1fr);gap:25px;margin-top:30px;padding-top:25px;border-top:1px solid var(--line)}
.dm-features article{position:relative;padding-left:30px}
.dm-features .n{position:absolute;left:0;top:2px;font-family:var(--mono);font-size:10.5px;color:var(--lime-ink);font-weight:600}
.dm-features h3{font-size:14px!important;font-weight:600!important;margin:0 0 6px!important;padding:0!important}
.dm-features p{font-size:12.5px!important;color:var(--muted);margin:0;line-height:1.7}

/* ---------- reading progress ---------- */
.dm-read{display:flex;gap:1.2rem;align-items:center;padding:1.2rem 1.5rem}
.dm-spinner{width:34px;height:34px;border-radius:50%;border:3px solid #e8e6db;border-top-color:#a9c900;animation:dm-spin 1s linear infinite;flex:none}
.dm-steps{display:flex;gap:20px;flex-wrap:wrap;margin-top:10px}
.dm-stage{font-family:var(--mono);font-size:10.5px;letter-spacing:1.2px;text-transform:uppercase;color:var(--faint);padding:6px 2px;border-bottom:2px solid var(--line)}
.dm-stage.cyc{animation:dm-stepcyc 4.8s infinite}
.dm-progress{height:3px;border-radius:99px;background:#e6e4d9;overflow:hidden;margin-top:14px;width:100%}
.dm-progress>i{display:block;height:100%;width:40%;border-radius:99px;background:#c4e21a;animation:dm-bar 1.3s ease-in-out infinite}
.dm-skel{height:14px;border-radius:7px;margin:.5rem 0;background:linear-gradient(90deg,#efede4 25%,#e2dfd3 50%,#efede4 75%);background-size:800px 100%;animation:dm-shimmer 1.4s infinite}
.dm-done{display:flex;gap:14px;align-items:center;background:var(--lime-soft);border-left:3px solid #cfee2e;border-radius:3px;padding:15px 20px;font-size:14px}
.dm-check{width:28px;height:28px;flex:none}
.dm-check circle{fill:#fff;stroke:#a9c900;stroke-width:2}
.dm-check path{fill:none;stroke:var(--ink);stroke-width:3;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:40;stroke-dashoffset:40;animation:dm-draw .6s .1s ease forwards}
.dm-empty{text-align:center;padding:34px 20px 30px;background:#fff;border:1px dashed var(--line2);border-radius:14px}
.dm-empty .fs{width:56px;height:62px;display:grid;place-items:center;background:var(--lime-soft);border-radius:13px;margin:0 auto 16px;color:var(--ink);transform:rotate(-5deg)}
.dm-empty .fs svg{width:34px;transform:rotate(5deg)}
.dm-empty h3{font-size:19px!important;font-weight:600!important;letter-spacing:-.4px;margin:0 0 4px!important;padding:0!important}
.dm-empty p{font-size:13px!important;color:var(--muted);margin:0}
.dm-slots{font-family:var(--mono);font-size:10.5px;letter-spacing:2px;color:var(--faint);text-transform:uppercase;margin:10px 4px 0}

/* ---------- sidebar (dark) ---------- */
section[data-testid="stSidebar"],section[data-testid="stSidebar"]>div{background:var(--dark)!important;border-right:0}
section[data-testid="stSidebar"]:is([aria-expanded="true"],[data-collapsed="false"]){min-width:248px;width:248px!important}
[data-testid="stSidebarContent"]{padding-left:0!important;padding-right:0!important}
[data-testid="stSidebarUserContent"]{padding:1.3rem 1rem 1rem!important}
section[data-testid="stSidebar"] :where(p,span,label,small,li){color:var(--dark-text)}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]{width:100%}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.2rem}
section[data-testid="stSidebar"] hr{border-color:var(--dark-line)!important;margin:1rem 0!important}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#6c6d65!important;font-family:var(--mono);font-size:10px!important;letter-spacing:1.4px}
section[data-testid="stSidebar"] .stButton>button{width:100%;justify-content:flex-start;border:0;background:transparent;color:#c9cac2;box-shadow:none;border-radius:10px;
  padding:.64rem .9rem;font-size:14px;font-weight:450;text-align:left;min-height:0}
section[data-testid="stSidebar"] .stButton>button div,section[data-testid="stSidebar"] .stButton>button p{justify-content:flex-start;text-align:left;color:inherit;font-size:14px;font-weight:450}
section[data-testid="stSidebar"] .stButton>button p::before{content:"";display:inline-block;width:6px;height:6px;border-radius:50%;background:#55564e;margin-right:13px;position:relative;top:-1px}
section[data-testid="stSidebar"] .stButton>button:hover{background:#171814;color:#fff;border:0}
section[data-testid="stSidebar"] .stButton>button[kind="primary"],section[data-testid="stSidebar"] .stButton>button[data-testid="stBaseButton-primary"]{
  background:var(--dark2)!important;border:0!important;color:#fff!important;box-shadow:none;font-weight:500}
section[data-testid="stSidebar"] .stButton>button[kind="primary"] p,section[data-testid="stSidebar"] .stButton>button[data-testid="stBaseButton-primary"] p{color:#fff!important;font-weight:500}
section[data-testid="stSidebar"] .stButton>button[kind="primary"] p::before,section[data-testid="stSidebar"] .stButton>button[data-testid="stBaseButton-primary"] p::before{background:var(--lime)}

/* ---------- buttons ---------- */
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{border-radius:10px;font-size:13.5px;font-weight:500;padding:.62rem 1.1rem;min-height:0;
  border:1px solid var(--line2);background:#fff;color:var(--ink);box-shadow:none;transition:border-color .15s,background .15s}
.stButton>button p,.stDownloadButton>button p,[data-testid="stFormSubmitButton"]>button p{font-size:13.5px;font-weight:500;color:inherit}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stFormSubmitButton"]>button:hover{border-color:var(--ink);color:var(--ink);background:#fff}
.stButton>button[kind="primary"],[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primaryFormSubmit"],.stFormSubmitButton>button[kind="primaryFormSubmit"],
.stDownloadButton>button[kind="primary"]{background:var(--lime)!important;border:0!important;color:var(--ink)!important;font-weight:650;padding:.85rem 1.2rem;box-shadow:0 8px 20px -10px rgba(150,180,0,.9)}
.stButton>button[kind="primary"] p,[data-testid="stBaseButton-primary"] p,[data-testid="stBaseButton-primaryFormSubmit"] p{color:var(--ink)!important;font-weight:650;font-size:15px}
.stButton>button[kind="primary"]:hover,[data-testid="stBaseButton-primary"]:hover,[data-testid="stBaseButton-primaryFormSubmit"]:hover{background:var(--lime-hi)!important;color:var(--ink)!important}
.stButton>button:disabled,.stButton>button[kind="primary"]:disabled,[data-testid="stBaseButton-primary"]:disabled{background:#e7e5db!important;border:0!important;color:#a3a49b!important;box-shadow:none;cursor:not-allowed}
.stButton>button:disabled p{color:#a3a49b!important}
[data-testid="stFormSubmitButton"]>button{width:100%}
[data-testid="stFormSubmitButton"],[data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]){width:100%!important}
[data-testid="stMain"] .stButton:has(button[kind="primary"]),[data-testid="stMain"] .stButton:has([data-testid="stBaseButton-primary"]){width:100%}
[data-testid="stMain"] .stButton>button[kind="primary"],[data-testid="stMain"] .stButton>[data-testid="stBaseButton-primary"]{width:100%}
[data-testid="stMain"] [data-testid="stElementContainer"]:has(.stButton button[kind="primary"]),[data-testid="stMain"] [data-testid="stElementContainer"]:has(.stButton [data-testid="stBaseButton-primary"]),.st-key-read_go{width:100%!important}

/* ---------- inputs ---------- */
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="textarea"],[data-baseweb="select"]>div{background:#fff!important;border-color:var(--line2)!important;border-radius:10px!important}
.stTextInput input,.stTextArea textarea,.stNumberInput input,.stDateInput input{background:transparent!important;color:var(--ink)!important;font-size:14px}
[data-baseweb="select"]>div{min-height:46px}
[data-baseweb="input"]:focus-within,[data-baseweb="textarea"]:focus-within,[data-baseweb="select"]>div:focus-within{border-color:var(--ink)!important;box-shadow:0 0 0 3px #d8f64866!important}
[data-testid="stWidgetLabel"] p{font-family:var(--mono)!important;font-size:10px!important;letter-spacing:2.2px;text-transform:uppercase;color:var(--muted)!important;font-weight:500!important}
[data-testid="stForm"]{background:#fff;border:1px solid var(--line);border-radius:14px;padding:1.6rem 1.6rem .9rem;box-shadow:none}
.stRadio [role="radiogroup"] label p,[data-testid="stCheckbox"] label p,[data-testid="stToggle"] label p{font-family:var(--sans)!important;font-size:13.5px!important;letter-spacing:0;text-transform:none;color:var(--ink)!important}
[data-testid="stFileUploaderDropzone"]{background:#fff;border:1px dashed var(--line2);border-radius:14px;padding:1.7rem 1.4rem;transition:.2s;box-shadow:0 10px 30px -22px rgba(20,21,15,.4)}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--ink);background:#fcfcf8}
[data-testid="stFileUploaderDropzone"] small,[data-testid="stFileUploaderDropzoneInstructions"] span{font-family:var(--mono);font-size:10.5px;letter-spacing:1.2px;color:var(--faint)!important}
[data-testid="stFileUploaderDropzone"] button{color:var(--ink)!important;background:#fff;border:1px solid var(--line2)}
[data-testid="stFileUploaderDropzone"] button span,[data-testid="stFileUploaderDropzone"] button p{color:var(--ink)!important;font-family:var(--sans)}
[data-testid="stFileUploaderFile"]{background:#fff;border:1px solid var(--line2);border-radius:10px;padding:10px 12px;margin-top:8px}
[data-testid="stFileUploaderFileName"]{font-family:var(--mono);font-size:12.5px}
[data-testid="stFileUploaderFile"] small{font-family:var(--mono);font-size:10.5px;color:var(--faint)}

/* ---------- tabs: one white card with mono labels (react-aria tabs in recent Streamlit, baseweb tabs in older ones) ---------- */
.stTabs{background:#fff;border:1px solid var(--line);border-radius:14px;overflow:hidden}
.stTabs [role="tablist"]{gap:30px;border-bottom:1px solid var(--line);padding:0 28px;position:relative}
.stTabs [role="tab"]{background:none;padding:18px 0 16px;height:auto;color:var(--faint);position:relative;cursor:pointer}
.stTabs [role="tab"] p{font-family:var(--mono)!important;font-size:11px!important;letter-spacing:2.2px;text-transform:uppercase;font-weight:500;color:inherit}
.stTabs [role="tab"][aria-selected="true"]{color:var(--ink)!important}
.stTabs [role="tab"][aria-selected="true"] p{font-weight:700}
.stTabs .react-aria-SelectionIndicator,.stTabs [data-baseweb="tab-highlight"]{background:var(--ink)!important;height:2px}
.stTabs [data-baseweb="tab-border"]{background:transparent}
.stTabs [role="tabpanel"]{background:#fbfaf6;padding:24px 28px 22px}
.stTabs [data-testid="stForm"]{border:0;padding:0;background:transparent}
.stTabs .stTabs{border-radius:0;border:0}

/* ---------- metrics, tables, alerts ---------- */
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:14px;padding:16px 20px}
[data-testid="stMetricLabel"] p{font-family:var(--mono)!important;font-size:10px!important;letter-spacing:2px;text-transform:uppercase;color:var(--faint)!important}
[data-testid="stMetricValue"]{font-size:26px;font-weight:600;letter-spacing:-1px}
[data-testid="stAlert"]{border-radius:6px;font-size:13px;animation:dm-in .3s both}
[data-testid="stAlert"] p{font-size:13px}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:#fff}
[data-testid="stExpander"] summary p{font-size:13.5px;font-weight:500}
[data-testid="stDataFrame"]{border-radius:10px;overflow:hidden;border:1px solid var(--line)}
[data-testid="stImage"] img{border-radius:8px;border:1px solid var(--line)}
.stProgress>div>div>div>div{background:#c4e21a}
pre,code{background:transparent!important;color:#3a3b33;font-family:var(--mono)!important;font-size:12.5px!important}
[data-testid="stCode"],[data-testid="stCodeBlock"]{background:transparent!important}
[data-testid="stToast"]{border-radius:8px}

/* ---------- charts (documind.ui.charts) ---------- */
@keyframes dm-draw1{to{stroke-dashoffset:0}}
@keyframes dm-sweep{from{stroke-dasharray:0 var(--c)}to{stroke-dasharray:var(--len) var(--c)}}
@keyframes dm-grow{from{width:0}to{width:calc(var(--w)*1%)}}
@keyframes dm-rise{from{transform:scaleY(0)}to{transform:scaleY(1)}}
@keyframes dm-cell{from{opacity:0}to{opacity:1}}
@keyframes dm-slide{from{opacity:0;transform:translateX(-12px)}to{opacity:1;transform:none}}

.dm-chart h4{margin:0 0 .15rem!important;font-size:16px!important;font-weight:600!important;letter-spacing:-.3px;padding:0!important}.dm-chart .body{margin-top:.9rem}
.dm-chart small,.dm-kpi small{font-size:11.5px}
.dm-spark{overflow:visible;flex:none}
.dm-spark .line{stroke-dasharray:1;stroke-dashoffset:1;animation:dm-draw1 1.2s ease forwards}
.dm-spark .area{animation:dm-in 1s .3s both}
.dm-spark .dot{transform-box:fill-box;transform-origin:center;animation:dm-pop .4s 1.1s both}
.dm-kpi .top{display:flex;gap:.6rem;align-items:center}
.dm-kpi .val{font-size:32px;font-weight:600;letter-spacing:-1.2px;line-height:1.1;margin:10px 0 6px}
.dm-kpi .foot{display:flex;justify-content:space-between;align-items:flex-end;gap:.5rem}
.dm-delta{display:inline-block;font-family:var(--mono);font-size:10px;letter-spacing:.5px;font-weight:600;padding:2px 8px;border-radius:999px;margin-right:.4rem;background:#eceadf;color:var(--muted)}
.dm-delta.up{background:var(--lime-soft);color:#3c4700}.dm-delta.down{background:#fbe0d9;color:#8a2c1a}
.dm-donut{display:flex;gap:1.3rem;align-items:center;flex-wrap:wrap}
.dm-donut .ring{position:relative;flex:none}
.dm-donut .seg{animation:dm-sweep 1s cubic-bezier(.3,.7,.2,1) both}
.dm-donut .mid{position:absolute;inset:0;display:grid;place-content:center;text-align:center}
.dm-donut .mid b{font-size:30px;font-weight:500;letter-spacing:-1px;line-height:1}.dm-donut .mid small{font-family:var(--mono);font-size:9.5px;letter-spacing:1.6px;text-transform:uppercase;color:var(--faint)}
.dm-legend{flex:1;min-width:150px}
.dm-legend .row{display:grid;grid-template-columns:10px 1fr auto 44px;gap:.55rem;align-items:center;margin:.4rem 0;font-size:13px;animation:dm-slide .4s both}
.dm-legend .row i{width:10px;height:10px;border-radius:3px}.dm-legend .row small{color:var(--muted);text-align:right;font-family:var(--mono);font-size:11px}
.dm-hbars{display:flex;flex-direction:column}
.dm-hbar{display:grid;grid-template-columns:minmax(90px,40%) 1fr auto;gap:.65rem;align-items:center;margin:.45rem 0}
.dm-hbar .l{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:13px;color:var(--muted)}
.dm-hbar .t{height:6px;border-radius:99px;background:#eceadf;overflow:hidden}
.dm-hbar .t i{display:block;height:100%;width:calc(var(--w)*1%);border-radius:99px;animation:dm-grow .9s cubic-bezier(.3,.7,.2,1) both}
.dm-hbar b{font-family:var(--mono);font-size:12px;font-weight:500;min-width:2.4rem;text-align:right}
.dm-hist{display:flex;gap:6px}
.dm-hist .col{flex:1;min-width:0;display:flex;flex-direction:column;align-items:center;gap:4px}
.dm-hist .col small{height:1rem;color:var(--muted);font-family:var(--mono);font-size:10px}
.dm-hist .bar{flex:1;width:100%;display:flex;align-items:flex-end}
.dm-hist .bar i{display:block;width:100%;min-height:3px;border-radius:4px 4px 1px 1px;transform-origin:bottom;animation:dm-rise .8s cubic-bezier(.3,.7,.2,1) both}
.dm-hist .col span{font-family:var(--mono);font-size:9.5px;color:var(--faint)}
.dm-heat{display:grid;grid-template-columns:38px repeat(24,minmax(0,1fr));gap:3px;align-items:center}
.dm-heat .c{aspect-ratio:1;border-radius:3px;background:rgba(125,163,0,var(--a));animation:dm-cell .4s both}
.dm-heat .c:hover{outline:2px solid var(--ink)}
.dm-heat .d,.dm-heat .h{font-family:var(--mono);font-size:9.5px;color:var(--faint)}.dm-heat .h{text-align:center}
.dm-feed .item{display:flex;gap:.8rem;align-items:center;padding:.7rem .2rem;border-bottom:1px solid var(--line);animation:dm-slide .4s both;font-size:13px}
.dm-feed .item:last-child{border-bottom:0}
.dm-feed .nm{flex:1;min-width:0}.dm-feed .nm b{display:block;font-family:var(--mono);font-size:12.5px;font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.dm-feed .nm small{color:var(--muted)}
.dm-feed .cf{font-family:var(--mono);font-weight:600;color:var(--lime-ink)}

@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}.dm-count>i{display:inline}.dm-count::before{content:none}}
@media (max-width:1100px){.block-container{padding:6rem 22px 3rem!important}.dm-h1{font-size:42px!important}}
@media (max-width:760px){.dm-doc{display:none}.dm-features{grid-template-columns:1fr;gap:17px}.dm-h1{font-size:36px!important;letter-spacing:-2px!important}.dm-rescard{flex-direction:column;align-items:flex-start}
  .dm-topbar{padding-left:60px}.dm-pill-user span{display:none}}
</style>
"""

AUTH_CSS = """<style>section[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="collapsedControl"]{display:none}.dm-topbar{display:none}.block-container{padding-top:3rem!important}</style>"""

LOGO_SVG = """<svg width="38" height="42" viewBox="0 0 38 42" aria-hidden="true"><path d="M5 1.5h19l9 9V40.5H5Z" fill="none" stroke="#e8e8e1" stroke-width="1.6"/><path d="M24 1.5v9h9" fill="none" stroke="#e8e8e1" stroke-width="1.6"/>
<rect x="11" y="19" width="8" height="8" rx="1" fill="#d8f648"/><path d="M22 21h7M22 25h7M11 32h18" stroke="#e8e8e1" stroke-width="1.6" stroke-linecap="round"/></svg>"""
LOGO_SVG_PAPER = LOGO_SVG.replace("#e8e8e1", "#14150f").replace("#d8f648", "#c4e21a")


def brand_html(tagline: str = "Read · Check · Export", on_paper: bool = False) -> str:
    small = f"<small>{escape(tagline)}</small>" if tagline else ""
    return f'<div class="dm-brand{" paper" if on_paper else ""}">{LOGO_SVG_PAPER if on_paper else LOGO_SVG}<div><div class="nm">Docu<b>Mind</b></div>{small}</div></div>'


def step_html(num: str, text: str) -> str:
    """The small tag above a title: a black number chip and a mono line ("01  STEP ONE - DROP A DOCUMENT")."""
    return f'<div class="dm-step">{f"<b>{escape(num)}</b>" if num else ""}<span>{escape(text)}</span></div>'


def eyebrow_html(text: str) -> str:
    return step_html("", text)


def initials(name: str) -> str:
    parts = [p for p in (name or "?").replace("@", " ").split() if p]
    return ((parts[0][0] + (parts[1][0] if len(parts) > 1 else "")) if parts else "?").upper()


def avatar_html(name: str, size: int = 44) -> str:
    return f'<div class="dm-avatar" style="width:{size}px;height:{size}px;font-size:{size * 0.38:.0f}px">{escape(initials(name))}</div>'


def user_chip_html(name: str, email: str, online: bool = True) -> str:
    """The person at the bottom of the sidebar: a round letter, the name, a mono line under it."""
    return f'<div class="dm-side-user"><span class="av">{escape(initials(name)[:1])}</span><div>{escape(name)}<small>{escape(email)}</small></div></div>'


def side_label_html(text: str) -> str:
    return f'<div class="dm-side-label">{escape(text)}</div>'


def models_html(available: dict, types: tuple[str, ...] = ("invoice", "receipt", "cheque", "contract")) -> str:
    rows = "".join(f'<div class="m{"" if available.get(t) else " off"}"><i></i><span>{escape(TYPE_LABEL[t])}</span></div>' for t in types)
    return (f'<div class="dm-models">{rows}</div><div class="dm-key"><div><i></i><span>Model installed</span></div><div class="o"><i></i><span>Not trained yet</span></div></div>')


def connected_html(text: str) -> str:
    return f'<div class="dm-conn"><i></i><span>Connected · {escape(text)}</span></div>'


def sideline_html() -> str:
    return '<hr class="dm-sideline">'


def topbar_html(section: str, page: str, user_name: str) -> str:
    """The fixed bar above the page: breadcrumb (INTAKE / READ DOCUMENTS) on the left, the person on the right."""
    return (f'<div class="dm-topbar"><span>{escape(section)}<span class="sep">/</span><b>{escape(page)}</b></span>'
            f'<span class="dm-pill-user"><i>{escape(initials(user_name)[:1])}</i><span>{escape(user_name)}</span></span></div>')


def page_header_html(title: str, subtitle: str = "", icon: str = "", eyebrow: str = "", step: tuple[str, str] | None = None) -> str:
    """Step tag (or a mono eyebrow) + a big tight title whose last word is bold + a grey introduction (`icon` is kept for compatibility and ignored)."""
    words = title.split()
    head = (f'{escape(" ".join(words[:-1]))} <b>{escape(words[-1])}</b>' if len(words) > 1 else f"<b>{escape(title)}</b>")
    tag = step_html(*step) if step else (eyebrow_html(eyebrow) if eyebrow else "")
    return f'<div class="dm-up">{tag}<h1 class="dm-h1">{head}</h1>{f"<p class=dm-lead>{escape(subtitle)}</p>" if subtitle else ""}</div>'


def section_head_html(title: str, pill: str = "", small: bool = False) -> str:
    return f'<div class="dm-sect{" s" if small else ""}"><h2>{escape(title)}</h2>{f"<span class=dm-pill>{escape(pill)}</span>" if pill else ""}</div>'


def note_html(label: str, text: str, tag: str = "") -> str:
    return (f'<div class="dm-note dm-up"><span class="ic">ⓘ</span><span><b>{escape(label)}</b> — {escape(text)}</span>{f"<span class=tag>{escape(tag)}</span>" if tag else ""}</div>')


def type_badge_html(doc_type: str) -> str:
    bg, fg = TYPE_TINT.get(doc_type, ("#eceadf", "#55564e"))
    return f'<span class="dm-badge" style="background:{bg};color:{fg}">{escape(TYPE_LABEL.get(doc_type, doc_type))}</span>'


def chip_html(text: str, kind: str = "") -> str:
    return f'<span class="dm-chip {kind}">{escape(text)}</span>'


def count_html(value: int) -> str:
    """A number that counts up from 0 (CSS @property animation). The real number stays in the text for browsers / readers that do not animate."""
    v = int(value)
    return f'<span class="dm-count" style="--to:{v}"><i>{v}</i></span>'


def stat_card_html(icon: str, label: str, value: str | int, sub: str = "", delay: int = 0) -> str:
    """A white card: mono caps label, big number, a grey line under it (`icon` is kept for compatibility and ignored)."""
    val = count_html(value) if isinstance(value, int) else escape(str(value))
    return (f'<div class="dm-card dm-up{f" dm-d{min(delay, 4)}" if delay > 0 else ""}"><div class="dm-stat"><div class="lab">{escape(label)}</div>'
            f'<div class="val">{val}</div>{f"<small class=dm-muted>{escape(sub)}</small>" if sub else ""}</div></div>')


def stat_grid_html(cards: list[tuple]) -> str:
    return '<div class="dm-grid">' + "".join(stat_card_html(*c, delay=i + 1) for i, c in enumerate(cards)) + "</div>"


def ring_html(percent: float, label: str = "CONF.") -> str:
    """The confidence ring: lime above 75, amber above 50, red below; the number inside, a mono caption under it."""
    p = max(0.0, min(100.0, float(percent)))
    color = "var(--lime)" if p >= 75 else "var(--warn)" if p >= 50 else "var(--bad)"
    return f'<div class="dm-ring" style="--to:{p:.0f};--c:{color}"><div class="in"><b>{p:.0f}</b><small>{escape(label)}</small></div></div>'


def result_card_html(name: str, doc_type: str, conf: float, n_fields: int, how: str, warnings: int) -> str:
    """The card of the selected document: ring, type badge, file name (mono), and one line: fields | how the type was found | checks."""
    ok = (f'<span><i class="dot"></i>all checks passed</span>' if not warnings else f'<span><i class="dot w"></i>{warnings} warning{"s" if warnings > 1 else ""}</span>')
    return (f'<div class="dm-rescard dm-up">{ring_html(conf * 100)}<div style="min-width:0"><div>{type_badge_html(doc_type)}</div><div class="dm-fname">{escape(name)}</div>'
            f'<div class="dm-meta"><span>{n_fields} field{"s" if n_fields != 1 else ""}</span><span>{escape(how)}</span>{ok}</div></div></div>')


def results_table_html(rows: list[dict], selected: int | None = None) -> str:
    """rows: [{name, type (key or None), fields, conf (0-100 or None), warnings, status 'ok'|'check'|'error', note}] -> the table of the readings with a bar for the confidence."""
    head = "".join(f'<th{" class=r" if h == "Status" else ""}>{h}</th>' for h in ("File", "Type", "Fields", "Confidence", "Warnings", "Status"))
    body = []
    for i, r in enumerate(rows):
        conf = (f'<div class="dm-conf"><span>{r["conf"]:.0f}%</span><i><b style="--w:{max(0, min(100, r["conf"])):.0f}"></b></i></div>' if r.get("conf") is not None else '<span class="dim">-</span>')
        warn = r.get("warnings")
        st = r.get("status", "ok")
        label = {"ok": "OK", "check": "Check", "error": "Error"}.get(st, st)
        body.append(f'<tr class="{"sel" if i == selected else ""}"><td title="{escape(r.get("note", "") or "")}">{escape(r["name"])}</td><td class="t">{escape(TYPE_LABEL.get(r.get("type") or "", "-"))}</td>'
                    f'<td class="dim">{"-" if r.get("fields") is None else r["fields"]}</td><td>{conf}</td><td class="dim">{"-" if warn is None else warn}</td>'
                    f'<td class="r"><span class="dm-status {st}">{label}</span></td></tr>')
    return f'<div class="dm-tablewrap dm-up"><table class="dm-table"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def slots_html(n: int, limit: int | None = None, exts: str = "PDF, PNG, JPG") -> str:
    tail = f" · {n} of {limit} slots" if limit else (f" · {n} file{'s' if n != 1 else ''}" if n else "")
    return f'<div class="dm-slots">Drop files here · {escape(exts)}{tail}</div>'


ORBS_HTML = ""                                                              # the drifting coloured lights of the old dark look are gone


def live_html(text: str) -> str:
    return f'<span class="dm-live"></span><small class="dm-muted">{escape(text)}</small>'


FILE_SVG = ('<svg viewBox="0 0 48 48" fill="none" aria-hidden="true"><path d="M14 5h14l9 9v27H11V5h3Z" stroke="currentColor" stroke-width="2"/>'
            '<path d="M27 5v10h10M17 24h14M17 30h10" stroke="currentColor" stroke-width="2"/></svg>')


def features_html(items: list[tuple[str, str]] | None = None) -> str:
    """Three numbered columns (01 / 02 / 03)."""
    items = items or [("Read & structure", "The type is found for you, every field is located on the page and read."),
                      ("Check the alerts", "Amounts, dates, IBAN and signatures are checked against each other; what fails is listed."),
                      ("Export simply", "One CSV file per document type, never mixed, plus the JSON of each reading.")]
    return '<div class="dm-features">' + "".join(f'<article><span class="n">{i:02d}</span><h3>{escape(t)}</h3><p>{escape(d)}</p></article>' for i, (t, d) in enumerate(items, 1)) + "</div>"


def hero_html() -> str:
    """Left side of the sign-in page: brand, headline, a still document with its fields boxed, and the three numbered columns."""
    boxes = [("12%", "17%", "58%", "10%", "#9dbd00", "#eaf7a4", "TITLE"), ("12%", "37%", "40%", "7%", "#5f7fbf", "#dbe4f3", "DATE"),
             ("12%", "56%", "64%", "7%", "#3fa066", "#d7efdc", "AMOUNT"), ("12%", "75%", "46%", "7%", "#e0a42a", "#fbe9c0", "IBAN")]
    bx = "".join(f'<div class="bx" style="left:{l};top:{t};width:{w};height:{h};border-color:{c};background:{c}22"><span style="background:{bg}">{n}</span></div>' for l, t, w, h, c, bg, n in boxes)
    lines = '<div class="ln t"></div><div class="ln m"></div><div class="ln s"></div>' + '<div class="ln m"></div><div class="ln"></div><div class="ln s"></div>' * 2
    return (f'<div class="dm-hero dm-up">{brand_html(on_paper=True)}{step_html("00", "Document extraction")}<h1 class="dm-h1">From document <b>to data</b></h1>'
            '<p class="dm-lead">Invoices, receipts, cheques and loan contracts: DocuMind finds every field, checks the numbers against each other and gives you a clean CSV for each type.</p>'
            '<div class="dm-feat">' + "".join(chip_html(t) for t in ("Invoices", "Receipts", "Cheques", "Contracts")) + '</div>'
            f'<div class="dm-doc">{lines}{bx}</div>{features_html()}</div>')


def reading_html(filename: str, total: int = 1, index: int = 1) -> str:
    """Shown while a document is being read: spinner, the file name, the four stages (underlined one after the other, in CSS), a thin moving bar."""
    stages = ["01 · Finding the type", "02 · Locating the fields", "03 · Reading the text", "04 · Checking the values"]
    steps = "".join(f'<span class="dm-stage cyc" style="animation-delay:{i * 1.2:.1f}s">{escape(s)}</span>' for i, s in enumerate(stages))
    return (f'<div class="dm-card dm-read dm-up"><div class="dm-spinner"></div><div style="flex:1;min-width:0"><b style="font-family:var(--mono);font-size:13.5px">Reading {escape(filename)}</b> '
            f'<span class="dm-muted">({index}/{total})</span><div class="dm-steps">{steps}</div><div class="dm-progress"><i></i></div></div></div>')


def done_html(message: str, confetti: bool = True) -> str:
    return f'<div class="dm-done dm-up"><svg class="dm-check" viewBox="0 0 48 48"><circle cx="24" cy="24" r="22"/><path d="M14 25l7 7 13-15"/></svg><b>{escape(message)}</b></div>'


def skeleton_html(rows: int = 4) -> str:
    return "".join(f'<div class="dm-skel" style="width:{w}%"></div>' for w in (92, 78, 85, 60, 70, 88)[:rows])


def empty_html(icon: str, title: str, text: str) -> str:
    """A dashed white box with a file symbol (`icon` is kept for compatibility and ignored)."""
    return f'<div class="dm-empty dm-up"><div class="fs">{FILE_SVG}</div><h3>{escape(title)}</h3><p>{escape(text)}</p></div>'
