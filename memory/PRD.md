# SPX 0DTE desk - PRD
Problem: user's SPX 0DTE desk (Python static page, Render https://spx-desk-free.onrender.com) needs the live IBKR 0DTE option chain feed, running independently of the user's laptop. Read-only market data.
## Done (Dec 2026)
- Dockerfile, docker-compose.yml, render.yaml, .env.example: headless IB Gateway (gnzsnz image, paper login, read-only, auto restart) + autofeed.py web service
- autofeed.py now prices each snapshot over its own time to close (--expiry), same as build_static.py
- Verified publish pipeline offline with s10 snapshot; NOT yet run against a real gateway
## Backlog
- P0: user deploys Blueprint on Render with paper credentials, enables market-data sharing, first live check
- P1: session (realised vs implied) section in autofeed page; health endpoint
## Deployed Dec 23 2026 (Hetzner)
- Server spx-desk (id 182511366, cx23, nbg1) at https://91-99-168-239.sslip.io/ (user desk, password = DESK_PASSWORD secret). Code at /opt/spx-desk, docker compose, restart always. SSH key /root/.ssh/hz (Hetzner key spx-desk-deploy).
- First live publish 09:31 ET: 40 strikes, level 7319, quotes delayed (paper market-data sharing / subscriptions to check)
- Existing app code unchanged per user request; only deploy files added
- Dec 23: HTTPS via Caddy (sslip.io). Blocker seen 09:40 ET: IBKR error 10197 competing live session -> no data while live account logged in elsewhere
- Dec 23: daily archive: live_data + page volumes (survive restarts), archive container copies every snapshot to /opt/spx-desk/archive/<expiry>/ (beats autofeed's 40-file prune). Research logs (logs/*.csv for autolab) not yet built from archive.
- Dec 23: login_gate.py (HTML password form + 30-day cookie) in front of desk, because phone browsers did not show the Basic-auth box. Caddy -> login:8080 -> desk:10000. Tested by testing agent (iteration_1, all pass).
- Dec 23: login removed at user request (DESK_PUBLIC=yes); page is public.
