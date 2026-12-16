import { countryCode, tierLabel } from "@/lib/format";

/** A competition as listed: its country's code, its name and its tier ("ENG Premier League
 * TIER 1"), so leagues that share a name are told apart. */
export function CompLabel({ country, name, tier }: { country?: string | null; name: string; tier?: string | null }) {
  const code = countryCode(country);
  return (
    <>
      {code && <><span className="cc" title={country ?? ""}>{code}</span> </>}
      {name} <span className="tier">{tierLabel(tier)}</span>
    </>
  );
}
