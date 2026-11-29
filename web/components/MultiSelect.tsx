"use client";
import { useEffect, useLayoutEffect, useRef, useState } from "react";

export type Option = { value: string; label: string; group?: string };

/** A filter that takes several values: a select-style button opening a checkbox list.
 * Nothing ticked means all. Closes on Escape or a click outside. */
export function MultiSelect({ label, options, value, onChange, title }:
  { label: string; options: Option[]; value: string[]; onChange: (v: string[]) => void; title?: string }) {
  const [open, setOpen] = useState(false);
  const [right, setRight] = useState(false); // open leftwards when it would leave the screen
  const box = useRef<HTMLDivElement>(null);
  const menu = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    if (!open || !menu.current || !box.current) { setRight(false); return; }
    const b = box.current.getBoundingClientRect();
    setRight(b.left + menu.current.offsetWidth > window.innerWidth - 8);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent | TouchEvent) => {
      if (box.current && !box.current.contains(e.target as Node)) setOpen(false);
    };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", away);
    document.addEventListener("touchstart", away);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", away);
      document.removeEventListener("touchstart", away);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);

  const chosen = options.filter((o) => value.includes(o.value));
  const summary = chosen.length === 0 ? "All"
    : chosen.length === 1 ? chosen[0].label
    : chosen.length === 2 ? `${chosen[0].label}, ${chosen[1].label}`
    : `${chosen.length} selected`;
  const toggle = (v: string) => onChange(value.includes(v) ? value.filter((x) => x !== v) : [...value, v]);

  let lastGroup: string | undefined;
  return (
    <div className="multi" ref={box}>
      <span className="multi-label" title={title}>{label}</span>
      <button type="button" className="multi-button" aria-haspopup="listbox" aria-expanded={open}
              onClick={() => setOpen(!open)} title={chosen.map((o) => o.label).join(", ") || "All"}>
        <span className="multi-summary">{summary}</span><span aria-hidden className="multi-caret">▾</span>
      </button>
      {open && (
        <div className={right ? "multi-menu multi-menu-right" : "multi-menu"} ref={menu} role="listbox" aria-multiselectable="true" aria-label={label}>
          <button type="button" className="multi-all" onClick={() => onChange([])} disabled={value.length === 0}>
            All (clear)
          </button>
          {options.length === 0 && <span className="dim small">Nothing to choose</span>}
          {options.map((o) => {
            const head = o.group && o.group !== lastGroup ? o.group : null;
            lastGroup = o.group;
            return (
              <div key={o.value}>
                {head && <div className="multi-group">{head}</div>}
                <label className="multi-option">
                  <input type="checkbox" checked={value.includes(o.value)} onChange={() => toggle(o.value)} />
                  <span>{o.label}</span>
                </label>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
