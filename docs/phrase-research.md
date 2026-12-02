# Phrases and sections: what they are, and how djai tells them apart

The operator's report (2026-12-01): the booth showed Club Can't Handle Me as an
intro, a long build, and "drop" for the rest of the song. This page is the
research done in answer, and what changed because of it. The code is
`djai/sections.py`; the tests are `tests/test_sections.py`.

## What a phrase is

- **Units.** Four beats make a bar; bars group into phrases, "often 8 or 16
  bars long, although this varies between genres and individual tracks"
  (DJ.Studio). "In a typical arrangement, sections are eight bars long, but
  four- and 16-bar sections aren't unusual" (MusicRadar). djai's own research
  (`docs/dj_research.md` section 1) already used 8 bars as the unit DJs count in.
- **A section** is one or more phrases with one job in the song: an intro, a
  verse, a chorus. When DJs say "phrase" in a booth, they usually mean the
  section a phrase belongs to: "mix verse into verse, chorus into chorus"
  (DJ.Studio, in `dj_research.md` A3).
- **Software names them.** rekordbox's phrase analysis gives every part of a
  track one of seven phrase types: Intro ("an opening phrase"), Up ("a
  build-up phrase"), Down ("a breakdown phrase"), Chorus ("an uplifting
  phrase"), Bridge ("an interlude phrase"), Verse ("a phrase that does not
  apply to other phrases"), Outro ("an ending phrase") (The Disc DJ Store's
  guide to rekordbox phrase analysis). Pioneer's forum adds that rekordbox
  first sorts a track into a mood, HIGH (dance), MID (pop) or LOW (ballad), and
  only HIGH tracks get Up and Down; this is a forum answer, not the manual.
  DJ.Studio 5 detects intros, verses, choruses, bridges, buildups, drops and
  outros, and lets every phrase be corrected by hand. Neither says how it
  decides.

## How to tell the sections apart

From MusicRadar's guide to song sections unless marked. The right-hand
column is what djai reads for it.

| Section | What defines it | What djai reads |
|---|---|---|
| Intro | "Set up the song and lead into the verse"; often "one or two elements of the main backing track". Club intros are "16 bars or more of drums/percussion" | The first section, when nobody sings in it |
| Verse | "Verse lyrics are usually unique to each verse, like the stanzas of a poem" | Sung, and its lines do not come back elsewhere |
| Pre-chorus | The link into the chorus; "often needs to provide some sort of build" | Not told apart: it joins the verse or the chorus it sounds like |
| Chorus | "The most often-repeated bit of a song", with the main hook; "usually occurs at least twice"; "usually on a higher energy level than the verse"; mostly 8 bars, often 16 | Sung, and most of its lines are sung again elsewhere |
| Bridge (middle 8) | "A change of pace": main elements drop out, chords and melodies change; once, before the last chorus | Sung, new words, after the second chorus and before a later one |
| Breakdown | "The track will revert to its most basic components... the drums drop out completely" | The drums are out |
| Build | "Building tension gradually... doubling the speed of drum fills... risers" | The drums or the level rising, into a section with the drums |
| Drop | "The equivalent of a pop chorus"; dance drops "come in hard with a bass-heavy groove and full-height synth hook" | No one sings, the drums are in |
| Outro | The end; "often just the chorus repeated" or a stripped groove to mix out on | The last section, when nobody sings in it |

The music-analysis literature defines the chorus the same way: the most
repeated section. Verses are the hard part, "because verses tend to have weaker
similarity among themselves due to different lyrics" (Shiu, Jeong and Kuo,
ICME 2006). Repeated lyrics alone can find choruses (Watanabe and Goto, ISMIR
2020).

## What djai did, and why it failed

`analysis.detect_sections` found boundaries where the full mix's timbre,
harmony or loudness changed, and named each part by loudness alone: within
3 dB of the loudest part was a "drop". In pop, hip-hop and vocal dance music
the verses and the choruses are equally loud, so they were all "drop".
On Club Can't Handle Me that gave bars 24-120 as one drop. Its stems and words
say, bar by bar:

| Bars | What plays | Section |
|---|---|---|
| 0-8 | synth only: no drums, bass or voice | Intro |
| 8-24 | the hook ("stop and stare... can't handle me right now") over no beat | Chorus, no beat |
| 24-40 | rap, full drums and bass; no line comes back | Verse |
| 40-56 | the hook again, beat stripped out | Chorus, no beat |
| 56-72 | rap, full beat, new words | Verse |
| 72-88 | the hook over the full beat | Chorus |
| 88-104 | new words, drums dipping in and out | Bridge |
| 104-120 | the hook, full beat | Chorus |
| 120-124 | everything fades | Outro |

## What djai does now

When a track has stems (`python -m djai stems`), `djai/sections.py` reads, bar
by bar:

1. **Is the beat there?** The drums stem against its own loud bars. The bass
   counts towards a change, but not towards "the beat": a bass that lives in a
   synth the separation files under "other" (Animals) must not read as no beat.
2. **Is someone singing?** The vocal bars measured from the vocals stem.
3. **Does the line come back?** The transcribed words. A sung line (two bars)
   comes back when most of its telling words are sung together at least six
   bars away. Common words are left out, words are lightly stemmed so
   "handling" matches "handle", and two words must match, so a song's title
   word alone is not a repeat. Without trusted words, the vocal melody's
   repetition (chroma) stands in.

Boundaries go on the track's own phrase grid: the 4-bar lines the drums and
bass change on most, which can sit a bar off the grid's bar 1 (Club Can't
Handle Me's sections start on 9, 25, 41, 57, ...). A change in the sound may
start a section on any 4-bar line; a change in the words alone only on an
8-bar line. A change must hold: a two-bar stop inside a verse is not a section.
A section longer than 24 bars is cut on its strongest 8-bar line (sections run
8 or 16 bars), and a sung stretch under 8 bars joins its neighbour.

Each section gets two labels:

- **`label`**, the phrase: intro, verse, chorus, bridge, build, drop, breakdown,
  outro. This is what the booth shows.
- **`role`**, the energy role the mixing rules have always read: intro, build,
  drop, breakdown, outro. `drop` wherever the drums play, `breakdown` where
  they do not, `build` where they rise into a drop. A chorus sung over no beat
  is a chorus whose role is a breakdown.

The booth colours sections by role (the deck colour for the full beat, lighter
for a build, grey without a beat) and names them by phrase.

For the rules that look for *a drop* (lining two drops up, landing deck B on
one, the narrative's tension moves), a drop is where the beat comes back in
(`sections.drop_entries`), not every section boundary inside a run of full
beat.

`python -m djai analyze <folder>` applies this to every track that has stems,
without re-measuring anything else; tracks without stems keep the old
detector. A person's corrected structure is never touched.

## Measured on the 105-track crate

- **Club Can't Handle Me**: intro, chorus (no beat), verse, chorus (no beat),
  verse, chorus, bridge, chorus, outro, as read by hand above.
- **Every track** has at least one section with the full beat, and a median of
  8 sections (2 to 14; one 30-second file has 1).
- Labels across the crate: 387 chorus, 203 verse, 104 drop, 66 bridge, 57 outro,
  43 intro, 20 breakdown, 8 build sections.
- Spot checks by ear of the stems and words: Get Low, Gasolina, Yeah and Umbrella
  read as alternating verses and choruses; Animals as intro, drops, builds and
  breakdowns.

## Limits

- **Heuristics, not checked against a person's marking.** No track in the crate
  has hand-marked sections (BLOCKERS.md). The thresholds were set on Club Can't
  Handle Me, Yeah and Me And My Broken Heart, and each is commented with its
  measurement.
- **Songs that repeat everything.** Hips Don't Lie reads as choruses throughout:
  its verses reuse its hook lines.
- **Two verses back to back** with no change in the beat and no repeated words
  read as one verse: Umbrella's Jay-Z rap and Rihanna's first verse.
- **A third verse** after the second chorus is called a bridge.
- **Pre-choruses** are not told apart.
- **Transcription.** Words come from a manual batch (`scratch/phase7b/
  transcribe.py`). A track without trusted words falls back to the melody,
  which is less sure.

## Sources

- MusicRadar, "Anatomy of an arrangement: your guide to song sections" (2022):
  https://www.musicradar.com/tuition/tech/anatomy-of-an-arrangement-song-sections-explained-636608
- DJ.Studio, "10 Things You Need to Know About Phrase Detection in DJ.Studio
  5.0": https://dj.studio/blog/dj-studio-phrase-detection
- The Disc DJ Store, "Rekordbox Phrase Analysis guide":
  https://thediscdjstore.com/blog/phrase-analysis.html
- Pioneer DJ forum, moods and phrase types (forum answer):
  https://forums.pioneerdj.com/hc/en-us/community/posts/360000012063/comments/360000018943
- rekordbox 7 FAQ, mood classification: https://rekordbox.com/en/support/faq/rekordbox7/
- Shiu, Jeong and Kuo, "Similarity matrix processing for music structure
  analysis", ICME 2006: https://www.cecs.uci.edu/~papers/icme06/pdfs/0000789.pdf
- Watanabe and Goto, lyrics-based chorus detection, ISMIR 2020:
  https://staff.aist.go.jp/m.goto/PAPER/ISMIR2020POSTERwatanabe.pdf
- DeepChorus (He et al., 2022): https://arxiv.org/pdf/2202.06338v2.pdf
- DJ phrasing and section lengths: https://dj.studio/blog/phrasing-dj-mixing
  (via `docs/dj_research.md`)
