# djai

## Frontend / UI Rules

The booth UI is `static/` (index.html, app.js, style.css, wavemath.js,
dragmath.js), served by `djai/ui_server.py`, which pushes state at 20 Hz.
The design system is in @DESIGN.md: tokens, type, layout zones, components.

- Never change `ui_server.py`, engine code, API routes or the state payload
  for a UI change. The page consumes exactly the data it receives.
- Waveforms and playheads stay on `<canvas>`, drawn on `requestAnimationFrame`.
  No high-frequency DOM updates, and no layout reads or writes per frame.
  Mixer visuals change through CSS variables written only when they change
  (`setVar`).
- Vanilla JS and CSS only. No npm packages, build step, framework or new
  Python dependency.
- Fonts are bundled in `static/fonts/` (the booth may have no internet).
  Never link a font or script CDN.
- Never remove an existing control. Restyle or move it, and keep it working.
- Borrow DJ conventions (fader orientation, frequency colour-banding,
  deck/mixer zoning), never another product's logo, name, icons or
  complete colour scheme.
- Neutral true-black/grey palette. Green means go, amber means warning, red
  means danger, violet means AI. Colour never carries state alone; there is
  always a word or a shape too.
- PANIC, Cut and Stop go over HTTP, never the socket, and PANIC stays the
  largest control on screen.
- Tests pin some exact strings in `app.js` (the fader feed guard,
  `getBoundingClientRect`, `r.width * dpr`). Run the UI tests one file at a
  time: `python -m pytest -q tests/test_ui_drag.py`, then
  `tests/test_ui_page.py`, then `tests/test_ui_server.py`.
