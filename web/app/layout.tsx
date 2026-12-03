import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = { title: "adatta", description: "Probabilistic football projections" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="topbar">
          <Link href="/" className="brand">adatta</Link>
          <nav className="topnav"><Link href="/">Fixtures</Link><Link href="/played">Played</Link><Link href="/bets">Bets</Link><Link href="/edge">Edge</Link><Link href="/knockouts">Knockouts</Link><Link href="/ops">Ops</Link><Link href="/coverage">Coverage</Link><Link href="/teams">Teams</Link><Link href="/players">Players</Link><Link href="/backtests">Backtests</Link></nav>
          <span className="topbar-note">local · read-only · champion projections</span>
        </header>
        <main>{children}</main>
      </body>
    </html>
  );
}
