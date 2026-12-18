import type { NextConfig } from "next";

// Local only (docs/DASHBOARD_TASKS.md): the browser talks to Next, which proxies /api to the
// read-only FastAPI service on 127.0.0.1:8000.
const API = process.env.ADATTA_API ?? "http://127.0.0.1:8000";

const config: NextConfig = {
  poweredByHeader: false,
  // The proxy's limit (Next's default 30 s) is a backstop: the slow default views are kept
  // warm by the API (adatta/api/warm.py), but a cold one can take over 25 s.
  experimental: { proxyTimeout: 120_000 },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
  },
};

export default config;
