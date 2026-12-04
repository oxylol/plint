# Deploying CNC Studio on your own server

CNC Studio is one small Node.js process (`server.js`) that serves the web app and forwards chat requests to the
Claude API. Put it behind your web server for the domain and HTTPS. These steps are for Linux with systemd; the
example files are in `deploy/`.

## 1. Requirements

- Node.js 20 or newer (22 LTS recommended) and npm.
- A reverse proxy for the domain: Caddy or nginx (whichever the server already uses).
- An Anthropic API key, unless every user enters their own key in the app's Settings.

## 2. Install

```bash
sudo useradd --system --home /opt/cnc-studio --shell /usr/sbin/nologin cncstudio
sudo unzip cnc-studio.zip -d /opt            # creates /opt/cnc-studio
cd /opt/cnc-studio && sudo npm ci --omit=dev
sudo chown -R cncstudio:cncstudio /opt/cnc-studio
```

## 3. Configure

Copy `deploy/cnc-studio.env.example` to `/etc/cnc-studio.env`, fill it in, and make it readable by root only:

```bash
sudo cp deploy/cnc-studio.env.example /etc/cnc-studio.env
sudo chmod 600 /etc/cnc-studio.env
```

| Variable | Meaning |
|---|---|
| `PORT` / `HOST` | Where the app listens. Keep `HOST=127.0.0.1` and let the reverse proxy face the network. |
| `ANTHROPIC_API_KEY` | The server's key. Every Claude request from the app is billed to it. |
| `APP_PASSWORD`, `APP_USER` | Password-protects the whole site (browser login, user defaults to `cnc`). **Set it whenever the site is reachable from the internet**, otherwise anyone who finds it can use your API key. |
| `CNCSIM_TOOLS_DIR` | Optional folder with `TurnTools.ini` / `MillTools.millreg` copied from CncSimulator5, offered by *Tools → Import from CncSimulator5*. |
| `DATA_DIR` | Optional writable folder: the work (job, settings, tool libraries, target model) is kept there instead of in each browser, so every device opens the same job, and *Projects* (named jobs, in `DATA_DIR/projects/`) are kept there too. A browser's older, different job is saved in `DATA_DIR/backup/` before the server's replaces it. An API key typed into Settings stays in the browser. |

## 4. Run as a service

```bash
sudo cp deploy/cnc-studio.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now cnc-studio
journalctl -u cnc-studio -n 20     # should say "CNC Studio running at http://127.0.0.1:5178 (password protected …)"
```

## 5. Domain and HTTPS

Use `deploy/Caddyfile` (Caddy gets the certificate itself) or `deploy/nginx.conf` (then `certbot --nginx -d your.domain`).
Whatever proxy is used needs three things:

- **no response buffering**: Claude's answer is streamed (the app also sends `X-Accel-Buffering: no`);
- **long timeouts**: one answer can take several minutes (15 min is safe);
- **large request bodies**: drawings and PDFs sent to Claude go in the request (allow 60 MB).

## 6. Check

```bash
cd /opt/cnc-studio && npm run check                       # simulator + API-path tests, no key needed
curl -s -u cnc:YOUR_PASSWORD https://your.domain/api/status    # {"ok":true,...,"serverKey":true}
```

Open `https://your.domain`, log in, load *Examples → Mill job — plate machined on both sides* and ask Claude something.

## 7. Console agent (optional)

With Iteration 2 on, Settings → *Console agent* runs Claude as the Managed Agent "CNC Studio" in Claude Console. The
agent and its memory stores live in the workspace of the server's key and always use it (`ANTHROPIC_API_KEY`), never
a key typed into the browser. The switch stays greyed until the setup has run (on Plint, in the container):

```bash
docker exec cnc-studio node agent/setup.mjs
```

Elsewhere, run `node agent/setup.mjs` in the app folder with the service's `ANTHROPIC_API_KEY` and `DATA_DIR`. Run it
again after every deploy that changed the prompts (`prompts/`) or the tools (`server.js`); with nothing changed it
says "agent up to date". It:

- creates or updates the environment `cnc-studio`, the agent "CNC Studio" and the memory stores "CNC Studio shop
  book" and "CNC Studio lessons inbox" (one that `agent.json` has no id for is looked up by its exact name and
  adopted; with two of the same name setup stops and lists them);
- seeds the book from `agent/book/`, only the files the store does not have: it never overwrites what was edited in
  the Memory tab or in Console (a file deleted from the store as a whole comes back at the next run);
- writes `DATA_DIR/agent.json` (on Plint `/data/agent.json`, which is `data/cnc-studio/agent.json`): the ids, the
  agent's version and a hash of its definition, no secrets. The server re-reads it, so `/api/status` shows
  `agent.ready` and `memory.ready` without a restart; a browser sees it at its next page load;
- stops with a diff when the agent was edited in Console since the last run: bring the change into the repo and run
  again, or add `--force` to overwrite it with the repo's definition;
- never archives or deletes anything.

`--suffix " (test)"` with a scratch `DATA_DIR` builds a separate test set whose names end in " (test)"; setup refuses
an `agent.json` written for the other set.

`CNC_AGENT_BUDGET_CENTS` (optional): when set, every Console-agent session gets that spending cap, in whole US cents
(`300` = $3.00). It is unset on the live app; scratch tests use 300.

## Notes

- Without `DATA_DIR`, programs, jobs, the tool library and the target model are kept **in each user's browser** (local storage),
  per site address. With `DATA_DIR` they are kept on the server and every browser opens the same job (the last change wins;
  a tab that comes back after another device saved offers to load the newer job). Work made on `http://localhost:5178` does not show up on the domain: save it with *+ → Save job*
  there and open it on the server site. Re-import the tool registers with *Tools → Import register file…*
  (or put them in `CNCSIM_TOOLS_DIR`).
- Updating: replace the files (keep `/etc/cnc-studio.env`), run `npm ci --omit=dev`, `sudo systemctl restart cnc-studio`.
- Windows server: run `node server.js` as a service (for example with NSSM) with the same environment variables,
  and put Caddy for Windows in front of it with the same Caddyfile.
