/**
 * Light, dark or the system's setting. The choice is stored per browser and set as
 * `data-theme` on <html>; the stylesheet does the rest. index.html applies a stored choice before
 * the first paint, so the page never flashes the wrong theme.
 */
import { useCallback, useEffect, useState } from 'react';

export type ThemePref = 'system' | 'light' | 'dark';

const KEY = 'raven-theme';

export function readThemePref(): ThemePref {
  try {
    const v = localStorage.getItem(KEY);
    if (v === 'light' || v === 'dark') return v;
  } catch {
    /* storage unavailable */
  }
  return 'system';
}

/** Switches in one step: colour transitions are off for the switch, so nothing fades across. */
export function applyTheme(pref: ThemePref): void {
  const root = document.documentElement;
  const freeze = document.createElement('style');
  freeze.textContent = '*,*::before,*::after{transition:none!important}';
  document.head.appendChild(freeze);
  if (pref === 'system') delete root.dataset.theme;
  else root.dataset.theme = pref;
  void getComputedStyle(root).color; // apply the new colours while transitions are off
  requestAnimationFrame(() => requestAnimationFrame(() => freeze.remove()));
}

export function useTheme(): [ThemePref, (pref: ThemePref) => void] {
  const [pref, setPref] = useState<ThemePref>(readThemePref);
  const choose = useCallback((next: ThemePref) => {
    applyTheme(next);
    try {
      if (next === 'system') localStorage.removeItem(KEY);
      else localStorage.setItem(KEY, next);
    } catch {
      /* storage unavailable */
    }
    setPref(next);
  }, []);
  return [pref, choose];
}

/** A number that changes whenever the visible theme changes, by switcher or by the system. */
export function useThemeVersion(): number {
  const [version, setVersion] = useState(0);
  useEffect(() => {
    const bump = () => setVersion((v) => v + 1);
    const observer = new MutationObserver(bump);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    media.addEventListener('change', bump);
    return () => {
      observer.disconnect();
      media.removeEventListener('change', bump);
    };
  }, []);
  return version;
}
