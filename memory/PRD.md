# SPX 0DTE desk - PRD
Problem: user's SPX 0DTE desk (Python static page, Render https://spx-desk-free.onrender.com) needs the live IBKR 0DTE option chain feed, running independently of the user's laptop. Read-only market data.
## Done (Dec 2026)
- Dockerfile, docker-compose.yml, render.yaml, .env.example: headless IB Gateway (gnzsnz image, paper login, read-only, auto restart) + autofeed.py web service
- autofeed.py now prices each snapshot over its own time to close (--expiry), same as build_static.py
- Verified publish pipeline offline with s10 snapshot; NOT yet run against a real gateway
## Backlog
- P0: user deploys Blueprint on Render with paper credentials, enables market-data sharing, first live check
- P1: session (realised vs implied) section in autofeed page; health endpoint
