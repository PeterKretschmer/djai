# DJ software UI research

Phase 1 of the booth-screen review: how six DJ programs lay out a live
screen, and what djai should take from them. This covers UX patterns only.
djai copies no logo, brand name, icon, colour scheme or asset from these
programs.

Researched 2026-10-22, with 20 searches and page fetches in total.

## How to read this

- **(fetched)**: the page was fetched and read.
- **(snippet)**: the claim rests on search-result text. The page itself was
  not read, or it refused the fetch. Serato's support site and Digital DJ
  Tips both returned HTTP 403. Confidence is lower.
- **[uncertain]**: the source is thin, old, anecdotal or from a vendor.
- This research did not cover every topic for every program. Where nothing
  was found, the section says "not found". It does not guess.

## rekordbox (AlphaTheta / Pioneer DJ)

- Prep and performance are separate modes. EXPORT mode is for library work,
  playlists, cues and exporting to USB. PERFORMANCE mode is the screen used
  during a set, with a virtual layout that matches the controller. Sources:
  [rekordbox 7.2.18 manual](https://cdn.rekordbox.com/files/20260807093645/rekordbox7.2.18_manual_EN.pdf)
  (snippet: table of contents);
  [We Are Crossfader](https://wearecrossfader.co.uk/blog/rekordbox-export-mode/) (snippet).
- There are 5 screen layouts for each of the two modes
  ([feature overview](https://rekordbox.com/en/feature/overview/), fetched).
- Phrase analysis shows track structure on screen: "allows you to instantly
  grasp the track structure visually and anticipate its development"
  (feature overview, fetched).
- AI vocal detection draws a strip of vocal positions "on the top of the
  overall waveform" (feature overview, fetched).
- The key display has a Classic or an Alphanumeric format (feature overview,
  fetched).
- Dual Player in EXPORT mode lets you compare two tracks and find mix
  points with linked controls (feature overview, fetched).
- Automation is cue- and playlist-oriented. Intelligent Cue Creation learns
  cue positions, Intelligent Playlist fills playlists with similar tracks,
  and Mix Point Link presets the switch point between tracks (feature
  overview, fetched). The phrase analysis can also place hot cues and memory
  cues automatically
  ([FAQ](https://rekordbox.com/en/support/faq/operation-hints-7/), snippet).
  The feature page does not mention an automix.
- Complaint: one review says the interface "feels hectic and cluttered"
  ([MusicRadar](https://musicradar.com/reviews/tech/pioneer-rekordbox-dj-software-641705),
  snippet) [uncertain: one older review].

## Serato DJ Pro

- There are five display modes:
  - Vertical: decks at the sides, vertical waveforms in the middle.
  - Horizontal: decks at the sides, horizontal waveforms in the middle.
  - Extended: reduced deck information, horizontal waveforms the full width.
  - Stack: decks stacked down the left, waveforms to their right.
  - Library: the least deck information, the most library space.

  Source: [Serato support](https://support.serato.com/hc/en-us/articles/225122768) (snippet).
- When there is not enough room, switching the display mode can close open
  panels such as DJ-FX, Files or History (same article, snippet).
- Beatgrids are "the numbered lines on the waveform", and SYNC needs them to
  be right. With Simple Sync there is "no beat position indicator", and the
  grid lines are not shown
  ([Beatgrids](https://support.serato.com/hc/en-us/articles/202856014-Beatgrids-in-Serato-DJ),
  [SYNC](https://support.serato.com/hc/en-us/articles/203056994-SYNC-with-Serato-DJ), snippets).
- The Prepare panel holds the tracks you picked in advance for the set.
  It is a lightweight queue that sits beside the crates
  ([DJ Pro 4.0 overview](https://support.serato.com/hc/en-us/articles/14173738028175-Software-Overview-Serato-DJ-Pro-4-0), snippet).
- Day mode is a separate on/off control for bright rooms (DJ Pro 3.0
  overview, snippet).
- Praise: users like the simplicity and the overlapping waveforms
  ([DJTT forum](https://forum.djtechtools.com/t/serato-vs-traktor-my-user-experience/26310?page=3),
  snippet) [uncertain: old forum thread].
- Automix and AI: not found within this search budget.

## Traktor Pro (Native Instruments)

- The deck header shows the loaded track's details. Double-clicking it
  cycles through the deck layouts, from minimal to full: Micro, Small,
  Essential, Full and, in newer versions, Advanced
  ([NI online manual](https://docs.native-instruments.com/online-guides/traktor-pro-manual/en/traktor-overview), snippet).
- The Stripe is a whole-track overview with cue and loop markers. Clicking
  it jumps to that point (NI manual, snippet).
- The phase meter shows sync against the master deck or clock. It sits in
  the centre when the phases match, and an offset shows as a yellow bar on
  one side (NI manual, snippet).
- The "Small" layout still keeps the stripe, transport, tempo, phase meter,
  SYNC/MASTER and the header. The program shrinks, but it keeps the sync
  information (NI manual, snippet).
- Flexible beatgrids in Pro 4 allow several tempo zones in one track, plus
  a "sample-accurate beat-tick" to check a grid by ear
  ([NI community](https://community.native-instruments.com/discussion/34321/traktor-pro-4-flexible-beatgridding-beats-to-cue-issue), snippet).
- Complaint: adding grid markers resets the "beats to cue" counter, which
  breaks phrase mixing (NI community, snippet) [uncertain: one user report].
- Complaint: the interface is "a bit cluttered" and the waveforms are less
  informative ([DJTT forum](https://forum.djtechtools.com/t/serato-vs-traktor-my-user-experience/26310?page=3),
  snippet) [uncertain: old thread, early version].
- Automix and AI: not found within this search budget.

## VirtualDJ

- Automix runs from a list pane. Its "Will Play at" column shows when each
  track will start. Played tracks turn grey, the current track is
  highlighted, and the next track is the row below it
  ([manual: Automix](https://www.virtualdj.com/manuals/virtualdj/interface/browser/sideview/automix.html), fetched).
- By default, Automix uses a single deck. This leaves the other deck free
  for live mixing (manual, fetched).
- White markers on the waveform show where the automated transition starts
  and ends. Right-clicking either side opens the editor at the Mix In or Mix
  Out point (manual, fetched).
- The top bar of the Automix deck shows the playing track and the bottom
  bar shows the upcoming track. Both have progress bars (manual, fetched).
- The mix types are named in plain terms: Smart, three Fade variants,
  "Fade out, Cut in", and None. The Length setting is hidden when the type
  does not use it (manual, fetched).
- On a track row, the right-click actions "Mix now", "Play next" and
  "Repeat song" override the automation for that track (manual, fetched).
- The Automix Editor sets "how each pair of tracks will be mixed" (manual,
  fetched; that page gives no more detail).

## Engine DJ (Denon DJ / inMusic)

- The deck view is the same on standalone units, players and the desktop
  app. Engine 4.0 added a Layout Manager with 3 saved views, each with
  vertical or horizontal waveforms and 2 or 4 decks
  ([We Are Crossfader](https://wearecrossfader.co.uk/blog/engine-4-0/), fetched).
- Beat Phase / Beat Keeper is a 4-bar grid above the deck waveform. It
  "shows when a mix will be in phrase", and it says whether the incoming
  beat is too slow or too fast (We Are Crossfader, fetched).
- The library can show in every view, so you do not switch modes. The
  search bar is in the same place in performance and library modes, which
  helps "muscle memory" (We Are Crossfader, fetched).
- The expandable track list shows full waveform overviews with cues and
  loops in the list itself (We Are Crossfader, fetched).
- FX buttons flash while they are engaged (We Are Crossfader, fetched).
- Album art appears next to track names
  ([Engine DJ news](https://enginedj.com/news/articles/engine-dj-v4-0-now-available-new-modern-look-user-defined-performance-views), snippet).
- Complaint: on Windows, version 4.0.0 had the UI "stutter and reload",
  freezing for 1-2 s on a BPM change
  ([Engine community](https://community.enginedj.com/t/engine-dj-pc-win10-4-0-0-graphical-glitches-and-performance-issues/58685), snippet)
  [uncertain: one version].
- Complaint: one user calls the desktop software "woefully inadequate" for
  DJs who come from other brands
  ([Engine community](https://community.enginedj.com/t/engine-software/14890), snippet)
  [uncertain: one opinion].

## djay Pro (Algoriddim)

- Automix opens from the View modes menu. It has an on/off toggle and a
  "Mix now" control that moves to the next track at once
  ([help: Automix](https://help.algoriddim.com/user-manual/djay-pro-mac/mixing-basics/automix), fetched).
- White lines on the waveform mark where the track mixes in and where it
  mixes out (help page, fetched).
- The transition settings are effect, blend length and tempo handling. A
  pencil control edits the start and end points of a transition (help
  page, fetched).
- The 2021 Automix AI rewrite added an Automix browser for tracklists and
  three stem-based transitions with plain names: Dissolve, Riser and Echo
  ([MusicTech](https://musictech.com/news/gear/algoriddim-free-dj-software-djay-pro-ai-automix-and-neural-mix), snippet).
- Neural Mix shows stem waveforms side by side: vocals, drums and
  instruments ([Synthtopia](https://www.synthtopia.com/content/2020/06/18/djay-for-ios-adds-ai-powered-real-time-unmixing/), snippet).
- Complaint: long transitions start too late. A 30 s blend still began at
  -0:10 ([Algoriddim community](https://community.algoriddim.com/t/automix-transition-duration/3329), snippet)
  [uncertain: forum, older version].
- Complaint: the queue and the Automix list are separate, which confuses
  users ([Algoriddim community](https://community.algoriddim.com/t/djay-pro-2-automix-and-queue-issue/7629), snippet)
  [uncertain: forum].
- Not found: no source describes a countdown or progress display for the
  next automated transition.

## Patterns to adopt for djai

Ranked by impact on a live, AI-assisted set. The "djai today" notes come
from the Phase 2 audit.

1. **Mark the AI's mix-in and mix-out points on a whole-track overview.**
   VirtualDJ and djay mark them with white lines, and Traktor's Stripe shows
   the whole track. djai today draws only a "Mix" line on the zoomed live
   waveform. The page already receives `mix_in` and `mix_out` but never
   draws them.
2. **Show the phrase structure on the deck.** rekordbox uses phrase
   analysis, and Engine's Beat Keeper shows "when a mix will be in phrase".
   djai today draws phrase ticks, but the page receives section labels and
   never draws them.
3. **Name the next track and when it starts, without a click.** VirtualDJ
   shows "Will Play at" and a next-track bar. djai today already does this:
   the centre timeline shows the next track, a countdown and the technique.
   Keep it.
4. **Use a plain-language transition name and length.** VirtualDJ names
   mix types plainly, and djay uses Dissolve, Riser and Echo. djai today
   already shows the technique and "blends over N bars". Keep it.
5. **Stack full-width waveforms on one shared beat scale.** Serato has the
   Extended and Stack modes, and Engine has horizontal views. djai today
   already does this. Keep it.
6. **Give a glanceable phase indicator, not just a number.** Traktor uses a
   centred phase meter, and Engine shows too slow or too fast. djai today
   shows only "Drift N ms" text, in small type over the waveform. This is
   lower impact, because the engine beatmatches.
7. **Give a per-track override next to the automation.** VirtualDJ has
   "Mix now" and "Play next", and djay has "Mix now". djai today has Skip,
   Redo, Queue next and drag to queue. Keep these. There is no "Mix now",
   and adding one would need engine support (out of scope).
8. **Keep search and the library in one fixed place.** Engine keeps the
   search bar in the same spot in every mode. djai today has a collapsible
   panel at the right edge. Keep it.
9. **Never let the UI stall the set.** Engine 4.0's UI freezes are a
   complaint, and reliability is the first thing DJs ask for. djai today
   runs the UI off the audio thread, measures frame timing and has tests.
   Keep this, and test it in Phase 4.
10. **Keep prep out of the booth screen.** All six programs separate prep
    from performance. djai's preparation stays in the CLI (`analyze`,
    `import`). Do not add prep screens.
