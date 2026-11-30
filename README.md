# Gravion AI Browser Demo

A static, GitHub Pages-ready demo that runs bundled Gravion v3 specialist
weights directly in the browser.

## Files

- `index.html` — single-page demo UI.
- `app.js` — UI wiring and model loading.
- `inference.js` — browser/Node inference mirroring the Python v3 scorer.
- `demo-data.json` — compact demo weights generated from the Gravion repo.
- `generate_demo_data.py` — regenerates `demo-data.json` from the source weights.
- `test.js` — Node parity test against Python-side expected results.

## Run locally

```bash
python3 -m http.server 8000
# open http://127.0.0.1:8000
```

## Test

```bash
node test.js
```

Gravion AI by Priyanshu Kumar Thakur.
