/**
 * Project Raven's mark: a low-poly raven seen from below, wings spread, as in the pitch deck.
 * The sheen fill follows a raven's feathers (teal to violet); the mono version takes the text colour.
 */
import { useId } from 'react';

export const RAVEN_PATH =
  'M500,40 L513,66 L528,86 L534,108 L531,128 L522,146 L552,164 L640,154 L735,132 L815,110 L872,100 L968,112 ' +
  'L902,132 L982,152 L910,168 L978,196 L904,204 L956,238 L890,238 L922,276 L858,266 L800,282 L745,296 L690,300 ' +
  'L630,298 L580,290 L560,322 L552,366 L598,452 L562,478 L500,520 L438,478 L402,452 L448,366 L440,322 L420,290 ' +
  'L370,298 L310,300 L255,296 L200,282 L142,266 L78,276 L110,238 L44,238 L96,204 L22,196 L90,168 L18,152 ' +
  'L98,132 L32,112 L128,100 L185,110 L265,132 L360,154 L448,164 L478,146 L469,128 L466,108 L472,86 L487,66 Z';

export const SHEEN_STOPS = ['#5fe3d0', '#6fb2d6', '#7b83ff', '#b47cff'];

export function RavenMark({ size = 28, mono = false, className }: { size?: number; mono?: boolean; className?: string }) {
  const id = useId().replace(/:/g, '');
  return (
    <svg
      className={className}
      width={size}
      height={(size * 560) / 1000}
      viewBox="0 0 1000 560"
      aria-hidden="true"
      focusable="false"
    >
      {!mono && (
        <defs>
          <linearGradient id={`sheen-${id}`} x1="0" x2="1" y1="0" y2="0">
            {SHEEN_STOPS.map((c, i) => (
              <stop key={c} offset={i / (SHEEN_STOPS.length - 1)} stopColor={c} />
            ))}
          </linearGradient>
        </defs>
      )}
      <path d={RAVEN_PATH} fill={mono ? 'currentColor' : `url(#sheen-${id})`} />
    </svg>
  );
}
