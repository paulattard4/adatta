import type { Metadata } from "next";
import Link from "next/link";
import { FOOTER } from "@/lib/site";
import "./globals.css";

export const metadata: Metadata = { title: "adatta", description: "Probabilistic football projections" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="topbar">
          <Link href="/" className="brand">adatta</Link>
          <nav className="topnav"><Link href="/">Fixtures</Link><Link href="/played">Played</Link><Link href="/bets">Bets</Link><Link href="/edge">Edge</Link><Link href="/knockouts">Knockouts</Link><Link href="/congestion">Congestion</Link><Link href="/ops">Ops</Link><Link href="/coverage">Coverage</Link><Link href="/teams">Teams</Link><Link href="/players">Players</Link><Link href="/backtests">Backtests</Link><Link href="/settings">Settings</Link></nav>
          <span className="topbar-note">local · champion projections</span>
        </header>
        <main>{children}</main>
        {/* §18.1 (D96): on every page, through the layout */}
        <footer className="site-footer">{FOOTER}</footer>
      </body>
    </html>
  );
}
