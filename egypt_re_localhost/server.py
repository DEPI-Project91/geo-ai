"""Local server for the Egypt Real Estate dashboard.
Run:  python server.py        then open  http://localhost:8000
Needs: Python 3.9+ and pandas (pip install pandas)."""
import http.server, json, re, socketserver, sys, webbrowser
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent
HTML = ROOT / "egypt_re_dashboard.html"
CSV = ROOT / "data" / "Egypt_Real_Estate_Cleaned.csv"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000

df = pd.read_csv(CSV)

def const(name):
    """Read a one-line JS constant (e.g. const REG=[...];) from the dashboard."""
    m = re.search(r"^const %s=(.*?);$" % name, HTML.read_text(encoding="utf-8"), re.M)
    return json.loads(m.group(1))

def verify():
    """Re-compute the dashboard's hard-coded numbers from the CSV and compare."""
    out, ok = [], lambda n, a, b: out.append({"check": n, "dashboard": a, "csv": float(b), "ok": bool(a == b)})
    ok("rows", 18739, len(df)); ok("median price (M)", 10.5, round(df.price_egp.median() / 1e6, 1))
    ok("compounds", 1423, int(df.compound.nunique()))
    for n, c, p, k, s, _ in const("REG"):
        g = df[df.region == n]
        ok(f"{n}: listings", c, len(g)); ok(f"{n}: median price M", p, round(g.price_egp.median() / 1e6, 1))
        ok(f"{n}: price/sqm K", k, round(g.price_per_sqm.median() / 1e3)); ok(f"{n}: median size", s, round(g.size_sqm.median()))
    vc = df.type.value_counts()
    for n, c in const("TYPES"): ok(f"type {n}", c, int(vc[n]))
    br = pd.cut(df.price_egp, [0, 3e6, 5e6, 8e6, 12e6, 20e6, 50e6, np.inf]).value_counts().sort_index().tolist()
    for (n, c), v in zip(const("BR"), br): ok(f"bracket {n}", c, int(v))
    for n, c, k, r in const("CITY"):
        g = df[df.city.str.startswith(n)]; ok(f"city {n}: listings", c, len(g)); ok(f"city {n}: price/sqm K", k, round(g.price_per_sqm.median() / 1e3))
    return out

def stats():
    return {"rows": len(df), "regions": int(df.region.nunique()), "compounds": int(df.compound.nunique()),
            "median_price_egp": float(df.price_egp.median()), "median_price_per_sqm": float(df.price_per_sqm.median()),
            "median_size_sqm": float(df.size_sqm.median()), "by_region": df.region.value_counts().to_dict()}

class H(http.server.BaseHTTPRequestHandler):
    def send(self, body, ctype, code=200):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"): self.send(HTML.read_bytes(), "text/html; charset=utf-8")
        elif p == "/api/stats": self.send(json.dumps(stats()), "application/json")
        elif p == "/api/verify":
            r = verify(); self.send(json.dumps({"passed": all(x["ok"] for x in r), "checks": r}, indent=1), "application/json")
        elif p == "/data.csv": self.send(CSV.read_bytes(), "text/csv; charset=utf-8")
        else: self.send("Not found", "text/plain", 404)
    def log_message(self, *a): pass

if __name__ == "__main__":
    r = verify(); bad = [x for x in r if not x["ok"]]
    print(f"Data check: {len(r) - len(bad)}/{len(r)} dashboard numbers match the CSV", "OK" if not bad else bad)
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", PORT), H) as s:
        url = f"http://localhost:{PORT}"; print("Dashboard running at", url, "(Ctrl+C to stop)")
        webbrowser.open(url)
        try: s.serve_forever()
        except KeyboardInterrupt: print("\nStopped.")
