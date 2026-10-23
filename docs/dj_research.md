# DJ craft research

Phase 1 of the club-readiness work: how working DJs actually DJ, written as
concrete rules (DO / DON'T / TIP), each with the page it came from. It is the
evidence base for [the gap analysis](controller_gap_analysis.md) and for
what was built ([implementation log](implementation_log.md)).

Researched 2026-10-21 with web search and page fetches, in six parallel
passes (one per topic group). Nothing here is invented. Where sources
disagree, or only one weak source makes a claim, the rule is tagged
**[uncertain]** with who says what; every such item is also gathered in the
[index of uncertain items](#index-of-uncertain-items) near the end.

## How to read the tags

- **Source: URL**: the page was fetched and read.
- **(search snippet)** / **search-only** / **[search-snippet]**: the claim
  rests on search-result text because the page itself refused the fetch
  (403, 404, 429 or a paywall). Lower confidence.
- **[uncertain]**: sources disagree, or the evidence is thin.
- **Derived**: arithmetic, not a source claim.

## Source counts per topic

Distinct pages fetched and read. Snippet-only sources are extra. The stop
rule for this phase was "fewer than 3 credible sources for a core topic"; no
topic came close.

| Topic | Fetched | Snippet-only | Main publishers |
|---|---|---|---|
| 1. Phrasing and structure | 13 | 6 | DJ TechTools (articles, forum), Digital DJ Tips, We Are Crossfader, dj.studio, mixgraph, DJcity |
| 2. Beatmatching and tempo | 13 | 10 | Digital DJ Tips, DJ TechTools (articles, forum), Mixcloud, Dubspot |
| 3. Harmonic mixing | 12 | 5 | Mixed In Key, Dubspot, DJ TechTools, Digital DJ Tips, Skilz DJ Academy |
| 4. EQ technique | 13 | 3 | violetrecording, dj.studio, homedjstudio, We Are Crossfader, DJ TechTools, Digital DJ Tips, Pioneer DJM-900NXS2 manual, Native Instruments, VirtualDJ |
| 5. Transition types | 26 | ~12 | Digital DJ Tips, Digital DJ Pool, DJ TechTools, Mixed In Key, We Are Crossfader, mixgraph, DJ.Studio, DJ Courses Online, DJcity (Jazzy Jeff) |
| 6. Gain staging | 14 | 1 | Digital DJ Tips, DJ TechTools, Native Instruments, Algoriddim, VirtualDJ, Serato, Pioneer manual |
| 7. Set building and energy | 19 | 5 | Digital DJ Tips, Dubspot, Mixed In Key, DJ TechTools, UNVRS, 909originals, Thomann, We Are Crossfader |
| 8. Cues, loops, prep | 13 | 8 | We Are Crossfader, Digital DJ Pool, Digital DJ Tips, London Sound Academy, Mixed In Key |
| 9. Common mistakes | 17 | ~12 | as topic 5 |
| 10. James Hype | 10 | 5 | Hï Ibiza, FAZE, Headliner, Beatportal, MusicTech, Digital DJ Tips, We Are Crossfader |
| 11. David Guetta | 11 | 6 | NME, DJ Times, MusicTech, Sonic State, Rolling Stone AU, Dancing Astronaut, Ibiza Spotlight |

Thinnest sub-topics: **double drop** (1 fetched + 2 snippets) and
**power-down / brake** (2 fetched).

## Known gaps in the evidence

- **Reddit (r/DJs, r/Beatmatch) could not be reached**: the search tool's
  user agent is blocked and the mirrors failed. DJ TechTools, VirtualDJ,
  Ableton and Engine DJ forum threads stand in for community opinion.
- **Official Pioneer, rekordbox and Serato manual pages** mostly refused
  fetching (403/404). The DJM-900NXS2 manual (via manualsnet) and Native
  Instruments' support article were read; other vendor claims rest on
  snippets.
- **DJ Mag returned 403 on every page**, so DJ Mag interview claims about
  Guetta and Hype are snippet-only.
- **Vendor bias.** Mixed In Key sells key detection; Digital DJ Tips, We Are
  Crossfader and DJ.Studio sell courses; mixgraph labels its numbers as
  conventions, not measurements. Their rules are kept, and where a vendor is
  the only source the rule is weighted accordingly.
- **Not found at all:** how James Hype's "Hype Loops" and "Forearm Trick"
  work; whether he uses real-time stems; any source for Guetta "playing
  tracks short" or specific per-track durations; a numeric echo feedback
  value; a "load the next track N seconds early" rule.

## What djai already did before this research

djai was already a mature AI DJ (see [How a transition is made](explanation-transitions.md)
and [Tempo and key](explanation-tempo-and-key.md)), so many of the rules
below were already in the code. The [gap analysis](controller_gap_analysis.md)
marks each one present, partial or missing; the
[implementation log](implementation_log.md) says which rule each change
encodes.


## 1. Phrasing and structure

### A1. Units: beats, bars, phrases
- DO: Treat dance music as 4/4, so 1 bar = 4 beats. Sources: https://djtechtools.com/2015/10/22/phrase-mixing-throwback-thursday-dj-technique/ , https://dj.studio/blog/phrasing-dj-mixing , https://en.wikipedia.org/wiki/Phrasing_(DJ)
- DO: Model phrases as whole numbers of bars, usually 8 or 16 bars (8 bars = 32 beats). Sources: https://dj.studio/blog/phrasing-dj-mixing ("Usually, a phrase consists of 8 or 16 bars"), https://djtechtools.com/2014/11/16/how-to-dj-101-why-you-must-understand-phrasing/ ("phrases of 16 and 32 counts"; audible changes "typically occur every 32 counts", with Traktor's bars-per-phrase set to 8)
- TIP: Expect audible changes (new instrument, drum fill, crash, vocal entry, drum-pattern change) at phrase boundaries. Use them to detect boundaries. Sources: https://djtechtools.com/2014/11/16/how-to-dj-101-why-you-must-understand-phrasing/ , https://wearecrossfader.co.uk/blog/learning-to-listen-like-a-dj/
- TIP: Energy usually rises or falls at the start of a new phrase. Those points are candidate mix-in or mix-out points. Source: https://wearecrossfader.co.uk/blog/learning-to-listen-like-a-dj/
- **[uncertain] Canonical phrase length.** Digital DJ Tips says "bars are grouped into phrases of eight" (https://www.digitaldjtips.com/?p=2799229). Wikipedia says most music is built from 16-bar phrases (https://en.wikipedia.org/wiki/Phrasing_(DJ), and the article itself cites no sources). We Are Crossfader says phrases are "four, eight or sixteen bars long" (https://wearecrossfader.co.uk/blog/learning-to-listen-like-a-dj/). On the DJTT forum, user 3heads rejects 4-bar phrases and says house and techno phrases are 8 bars (https://forum.djtechtools.com/t/question-about-mixing-on-the-fly/41838). Engine implication: use an 8-bar base grid, and treat 16 and 32 bars as larger section units.
- DON'T: Assume every track obeys the 8/16/32 grid. On the DJTT forum, JasonBay calls it "close, but not true". 3heads warns of an extra bar at the end of a breakdown, and sparkbro says builds of odd length can leave the drop "a bar or two off". deevey notes that tracks with an extra beat at the start break the count. Source: https://forum.djtechtools.com/t/question-about-mixing-on-the-fly/41838
- DON'T: Count bars from file position 0. A 1- or 2-beat pickup before the grid start "will screw up your count". Count from the first real downbeat. Source: DJTT forum thread (search snippet) https://forum.djtechtools.com/t/really-quick-question-about-phrase-mixing/34019
- TIP: Hip-hop and pop use shorter phrases and intros (8 or 16 counts) than house and techno, so you may need loops to extend the intro. Sources: https://dj.studio/blog/phrasing-dj-mixing ; DJTT forum (search snippet) https://forum.djtechtools.com/t/tips-on-phrase-matching/49511

### A2. Typical EDM/house arrangement (bar counts)
- TIP: dj.studio gives these average section lengths in bars: Intro 16, Verse 16, Build-up 4-8, Chorus/1st drop 16, Breakdown 8-16, Verse 2 16, Build-up 2 4-8, Chorus 2/2nd drop 16, Bridge 16, Breakdown 2 8-16, Build-up 4-8, Final drop 16, Outro 16. They add that the structure "isn't set in stone". Source: https://dj.studio/blog/phrasing-dj-mixing
- TIP: The DJ intro is "usually drums and little else" and "usually sixteen or thirty-two bars". The outro is thinned back toward drums so the next track can come in underneath. Source: https://www.mixgraph.io/glossary/intro
- TIP: Across 63 records released in both versions, the extended mix ran a median 48 s longer than the radio edit (about 25.6 bars at 128 BPM, intro and outro combined). Source: https://www.mixgraph.io/glossary/intro
- DO: Prefer extended or club versions over radio edits for blending. Radio edits run about 3 minutes and reach the hook almost immediately, which leaves little room to mix. Sources: https://djcity.com.au/blog/radio-edit-vs-original-vs-extended-versions-of-music-tracks/ , https://www.mixgraph.io/glossary/intro
- TIP: Breakdowns are quieter and often percussion-free. Build-ups raise intensity, and the drop releases that tension. Rekordbox's electronic-mode labels for these sections are "Up" and "Down" (see B6). Source: https://dj.studio/blog/phrasing-dj-mixing

### A3. Mixing on the phrase: where the incoming track starts
- DO: Start the incoming track at a phrase boundary of the outgoing track, so its phrase boundaries line up with the outgoing track's from then on. Sources: https://en.wikipedia.org/wiki/Phrasing_(DJ) ("start the track to be mixed in at a phrase boundary"), https://www.digitaldjtips.com/?p=2799229 , https://djtechtools.com/2015/10/22/phrase-mixing-throwback-thursday-dj-technique/
- DO: Line up the end of the outgoing track's phrase with the start of the incoming track's phrase. Digital DJ Tips puts it as stopping one track and starting the other "so the outgoing track is at the end of a musical phrase and the incoming track is at the start of one". Source: https://www.digitaldjtips.com/questions-superstar-djs-make-fast-mixes-sound-great/
- DO: Cue the incoming track on its first downbeat, which is also beat 1 of its first phrase. Sources: https://www.digitaldjtips.com/?p=2799229 , https://wearecrossfader.co.uk/blog/3-ways-to-mix-house-music/
- DO: For a standard blend, start the mix at one of the final phrase changes of the outgoing track, with the incoming track entering on the first downbeat of its intro (fader closed, bass killed). Source: https://wearecrossfader.co.uk/blog/3-ways-to-mix-house-music/
- TIP: Time the entry so the outgoing phrase ends just as the incoming track's first major melodic element (synth, vocal or bass) arrives. Source: https://djtechtools.com/2015/10/22/phrase-mixing-throwback-thursday-dj-technique/
- TIP: Match like with like (verse to verse, chorus to chorus). Example: start the incoming intro as the outgoing chorus begins, so both end together and move into verses. Source: https://dj.studio/blog/phrasing-dj-mixing
- TIP: A common working method is to find the incoming drop or breakdown and cue 16 or 32 bars before it (beat-jump back 16 bars, or set a hot cue there), then press play when the outgoing track hits a phrase start (users deevey, TCMuc and JulianVeloso). TCMuc warns that a fixed "count back 16/32" habit gets boring over a whole night, and deevey notes it fails on 8- or 32-bar outros. Source: https://forum.djtechtools.com/t/question-about-mixing-on-the-fly/41838
- TIP: If you don't know a track, bring it in on a 32-beat (8-bar) phrase, swap the basses and bring in the mids before that phrase ends (user guiltyblade). Source: https://forum.djtechtools.com/t/question-about-mixing-on-the-fly/41838
- TIP: Slam or cut transitions still have to be phrase-aligned. Hitting play at exactly the right moment is "paramount". Cuts, drops, tempo changes and even silence are valid when the moment requires them. Source: https://www.digitaldjtips.com/questions-superstar-djs-make-fast-mixes-sound-great/
- TIP: For an end-to-end mix, start the next track "on the first beat of the next phrase" after the outgoing track finishes. For a fade-out, time the fade so the old track is gone just as the new one starts on beat 1 of a phrase. Source: https://www.digitaldjtips.com/?p=2799229

### A4. Blend length (bars)
- TIP: Bass-swap blend: 8 bars total, swapping the bass at bar 4 (old bass down, new bass up). Source: https://www.digitaldjtips.com/?p=2799229
- TIP: Seamless house blend: swap highs and mids over "around four bars" each, top-down (treble, then mids, then bass). Give the bass the longest swap, "over 8-16 bars or an entire phrase". Source: https://wearecrossfader.co.uk/blog/3-ways-to-mix-house-music/
- TIP: Hard EQ swap: switch highs at the start of a 4-bar section, bass on a phrase change, and mids at the next 4-bar boundary. Layering: swap the bass instantly on a phrase change and kill the outgoing track at the next phrase change. Source: https://wearecrossfader.co.uk/blog/3-ways-to-mix-house-music/
- TIP: Techno slow EQ blend example: incoming mids over about 16 bars, highs over about 6 bars, lows over about 3 bars, then a final fade-out over about 8 bars. Layering example: lows swapped over 8 bars, then the outgoing synth runs alone for 32 bars. Source: https://wearecrossfader.co.uk/blog/mix-like-a-techno-dj-3-ways-to-mix-techno/
- TIP: Long blends of 32 bars (128 beats), staged in 8-bar steps, are described by a Digital DJ Tips forum user. A techno DJ on the Ableton forum mixes the last and first 1.5-2 minutes and calls 16 bars "pretty short". Sources (search snippets): https://www.digitaldjtips.com/users/2shae/replies/ , https://forum.ableton.com/viewtopic.php?p=1269479
- TIP: For a minimal techno to house genre jump, keep the blend to 8-16 bars, because longer gets muddy. Source (search snippet): https://www.mixgraph.io/mixing-guide/transitions/minimal-techno-to-house
- DO: Keep vocal-on-vocal overlap to 4 or 8 bars at most. A 32-bar double-vocal overlap "is a mess", and layering two rap tracks for 16 bars "is almost always a failure". Bring vocals in at a phrase start, never mid-sentence, and let the outgoing vocal finish its phrase. Source: https://www.mixgraph.io/learn/vocal-mixing-guide
- **[uncertain] Single "typical" blend length.** No source gives one. Digital DJ Tips and the We Are Crossfader house guide center on 8-16 bars. A Spotify Community thread says Spotify's Mix limits transitions to 8 bars, and a user there notes that trance and techno usually use 16-64 bars (search snippet: https://community.spotify.com/t5/Closed-Ideas/Allow-more-flexibility-in-Mix/idi-p/7112253). Engine implication: make blend length a genre parameter, with 8 bars as a short default, 16-32 bars for house and techno, and up to 64 bars for trance and techno.

### A5. What happens off-phrase
- DON'T: Mix in mid-phrase. Even with a perfect beatmatch the mix sounds "slightly off", because the two structures are misaligned. Source: https://wearecrossfader.co.uk/blog/learning-to-listen-like-a-dj/
- DON'T: Let sections collide. Misaligned phrases give "a jarring, cluttered transition", for example a chorus dropping over a verse, clashing vocals or competing leads. Source: https://dj.studio/blog/phrasing-dj-mixing
- DON'T: Fire a cue point into a breakdown at an arbitrary moment. User mostapha says cues only help at the end of a phrase. Source: https://forum.djtechtools.com/t/question-about-mixing-on-the-fly/41838
- DO: Check by ear as well. "Use your ears and not your eyes" (D-Kem), and you should listen to the tracks repeatedly to learn their arrangements (JasonBay). Source: https://forum.djtechtools.com/t/question-about-mixing-on-the-fly/41838

## 2. Beatmatching, tempo changes and BPM jumps

### A1. Pitch fader ranges
- FACT: Pioneer CDJs offer four tempo ranges: ±6%, ±10%, ±16%, WIDE. A previous DJ leaving it on WIDE makes beatmixing "hard or impossible". Set it to what you're used to. — Source: https://www.digitaldjtips.com/stop-dont-spin-on-cdjs-until-youve-checked-these-5-settings/
- FACT (search-only): CDJ-350 tempo step resolution is 0.02% at ±6%, 0.05% at ±10/±16%, 0.5% at WIDE. A narrower range gives finer control. — Source: https://m.alza.cz/EN/pioneer-cdj-350-black-d472367.htm (spec page seen in search)
- TIP: ±8% or ±10% are called "pretty standard" pitch fader settings on forums. — Source (search-only): https://forum.djtechtools.com/t/maximum-bpm-deviation-from-original/70851
- TIP: Master Tempo is Pioneer's name for keylock. If you use keylock on a controller, turn Master Tempo on when playing CDJs. — Source: https://www.digitaldjtips.com/stop-dont-spin-on-cdjs-until-youve-checked-these-5-settings/

### A2. How far to stretch one track
- DO: Default limit is ±5% from the original BPM (95–105 for a 100 BPM track). Some DJs prefer 2–3%. "There are no hard and fast rules here. Trust your ears." — Source: https://www.digitaldjtips.com/?p=2183461
- DO: When beatmixing, deviate 5% max up or down. The author personally prefers 4%. A flat ±5 BPM is a simpler approximation. — Source: https://www.digitaldjtips.com/7-insider-tips-making-exciting-tempo-changes-djing/
- TIP: Forum figures for max deviation: ±4% (keithace); under 5% for deep house/techno (photojojo); "keep it under 6%" (Jester); ±3% without keylock, since 6% is roughly one key (soundinmotiondj). — Source: https://forum.djtechtools.com/t/maximum-bpm-deviation-from-original/70851
- TIP: One poster (deevey) gives separate limits. Without time stretch: ±6% with vocals, ±8% without. With time stretch: about −6/+16% with vocals, −10/+12% without. He reports "glitchy artifacts" when slowing further. — Source: https://forum.djtechtools.com/t/maximum-bpm-deviation-from-original/70851
- TIP: Vocals expose stretching sooner than instrumentals. This is based on deevey's lower limits with vocals, so treat vocal-heavy tracks more conservatively. — Source: https://forum.djtechtools.com/t/maximum-bpm-deviation-from-original/70851
- TIP: Deliberately extreme repitching can still be creative: tech house 125→105 (~16%), DnB 170→135 (~21%), 33⅓↔45 RPM (~36%). The track "doesn't sound like the original" but can have "surprising charms". This is a creative choice, not a mixing default. — Source: https://forum.djtechtools.com/t/maximum-bpm-deviation-from-original/70851
- TIP: In a DAW, one producer rarely goes past ±10%. At 44.1 kHz, "anything beyond 10% is pushing things". — Source: https://forum.djtechtools.com/t/maximum-bpm-deviation-from-original/70851
- TIP: For DnB and other fast genres, one forum user recommends staying within 1–2% because pitch shifts are more noticeable. — Source (search-only): https://forum.djtechtools.com/t/mixing-in-key-how-to-figure-out-pitch-of-song-that-you-pitch-up-down/60864
- [uncertain] The "safe" range without keylock varies by source: ±2–3% (DJTT forum, DDJT "some people"), ±4–5% (DDJT), ±6% (several forum posters). No source tested this. All are rules of thumb.

### A3. Keylock / Master Tempo and artifacts
- FACT: Keylock works best within ±6% of the original tempo. Quality drops further from the original. Simpler material holds up better. — Source: https://www.digitaldjtips.com/keylocking-dj-beginners/
- DO: After mixing in with keylock, slowly ride the tempo back to 0%, then turn keylock off. This "will return the sound quality to 100%". — Source: https://www.digitaldjtips.com/keylocking-dj-beginners/
- DO: Return the incoming track to its true tempo once the mix is done, ideally within the first minute. — Source: https://www.digitaldjtips.com/7-insider-tips-making-exciting-tempo-changes-djing/
- DO: For harmonic mixing, broadly keep keylock on. — Source: https://www.digitaldjtips.com/keylocking-dj-beginners/
- FACT: DJ TechTools (2014) compared keylock engines:
  - Older Master Tempo artifacts become audible past about 5%.
  - Traktor Pro 2 holds up to about ±30%, then "drops off a cliff".
  - Serato Pitch 'n Time was best overall and better at slowing down than speeding up (speeding up sounds "rushed").
  - Virtual DJ 7 held key but artifacted earliest.
  - Source: https://djtechtools.com/2014/03/16/keylock-in-dj-softwares-compared-serato-dj-traktor-pro-virtual-dj
- FACT (search-only): Keylock produces phasing on tracks with strong, clear beat and bass (e.g. psytrance), and filtered kicks can sound bad. This is from user reports on the Engine DJ forum. — Source: https://community.enginedj.com/t/key-lock-background-phased-sound/28737
- TIP (search-only): Some DJs turn keylock off for large moves because stretch artifacts are more obvious than the key shift. — Source: https://www.mixgraph.io/glossary/key-lock
- TIP: Low-bitrate files (128 kbps) degrade badly with keylock. 320 kbps tolerates "a bit". — Source (search-only): https://forum.djtechtools.com/t/keylock/8132
- [uncertain] When keylock artifacts become audible depends on the engine and the material. Sources give ~5% (old Master Tempo, DJTT), ~6% (DDJT), up to ~30% before failure (Traktor, DJTT 2014). Modern engines are likely better, but no current test was found.

### A4. BPM jumps between consecutive tracks
- DO: Split the difference: mix at the midpoint. For a 120→126 transition, mix at 123 so both tracks stay near their original tempos. — Source: https://www.digitaldjtips.com/7-insider-tips-making-exciting-tempo-changes-djing/
- DO: For a 10 BPM gap, share it: slow the outgoing track 130→125 and raise the incoming track 120→125 (5 BPM each). Don't sync the new track all the way to 130. — Source: https://www.digitaldjtips.com/how-to-change-tempo-dj-sets/
- DO: Apply the same % limit to both tracks. For example, 120→125 and incoming down to 125 keeps each under ~5% off. — Source: https://www.digitaldjtips.com/?p=2183461
- TIP: The "book" rule is to stay within ~4 BPM. The author breaks it when keys match, because crowds tolerate an immediate tempo change more if keys match. For a big jump, step through an intermediate key-matched track. — Source: https://www.digitaldjtips.com/4-ways-harmonic-mixing-can-rescue-your-dj-sets/
- FACT: Most pop and dance transitions stay within ±6% of the source tempo. Larger jumps need longer blends, filter sweeps, or off-beat cuts. — Source: https://blog.dubspot.com/harmonic-mixing-w-dj-endo-part-1

### A5. Techniques for big tempo changes
- DO: Gradual ride: nudge tempo about 1 BPM every 30 seconds in small steps. — Source: https://www.digitaldjtips.com/how-to-change-tempo-dj-sets/
- DO: Make tempo adjustments slowly over a couple of minutes, and off the beat, where the audience doesn't expect a change. — Source: https://www.digitaldjtips.com/7-insider-tips-making-exciting-tempo-changes-djing/
- TIP: Fast keylock ride at the end of a track: during the last chorus, drop tempo sharply (e.g. 115→85) with keylock on, then beatmatch the next track when the chorus ends. It may sound "a bit ropey", but the crowd is focused on the change. — Source: https://www.digitaldjtips.com/how-to-change-tempo-dj-sets/
- DO: Use the break to change tempo. Bring in a much slower or faster track at the start of a long break (e.g. 140→115 over a 3-minute break) so the crowd has lost the old tempo by the time the beat returns. — Source: https://www.digitaldjtips.com/how-to-change-tempo-dj-sets/
- DON'T: Don't audibly slow a playing beat. Pitch down only while the beat is quiet or absent, e.g. during a breakdown after echoing out the faster track. — Source (search-only): https://forum.djtechtools.com/t/switching-from-140-bpm-down-to-128-bpm-need-help/64330
- TIP: Cut on a non-tempo link: a shared vocal type, guitar, riff, or breakbeat. In EDM sets use this "one or two times a set". — Source: https://www.digitaldjtips.com/how-to-change-tempo-dj-sets/
- TIP: Drop the new track at its hook, or cut to an acapella or beatless break at the new tempo. Surprise and silence are "the best tricks up any DJ's sleeve". A clean drop from one speed to another is fine if done well. — Source: https://www.digitaldjtips.com/7-insider-tips-making-exciting-tempo-changes-djing/ and https://www.digitaldjtips.com/?p=2183461
- TIP: Percussion-loop bridge: beatmatch a keylocked percussion loop to the outgoing track, retime the loop once it plays alone, then mix in the new track. — Source: https://www.digitaldjtips.com/how-to-change-tempo-dj-sets/
- TIP: Echo out: set echo to 1 beat, engage it on the last beat of the outgoing phrase, and close the fader. Start the new track on a phrase or bar line (usually 16 bars). — Source (search-only): https://wearecrossfader.co.uk/blog/3-easy-transitions-to-mix-any-genre/
- TIP: Other jump tools from DJs: echo-freeze (favourite), spinback, tape-stop, a crossfader slam into a vocal-only intro, a beatless loop of the incoming track blended over the playing one, and loop-roll builds (8 bars down to 1/4 beat). — Source: https://forum.djtechtools.com/t/tips-for-mixing-different-genres-or-making-bpm-jumps/31218
- TIP: For mixed house and dubstep, play everything at a compromise of about 130–135 BPM. — Source: https://forum.djtechtools.com/t/tips-for-mixing-different-genres-or-making-bpm-jumps/31218
- TIP (2007 forum): A ping-pong delay can mask a 105→90 shift. — Source (search-only): https://forum.ableton.com/viewtopic.php?p=217106

### A6. Half-time / double-time
- DO: Mix a track at exactly half or double the playing BPM (e.g. 60↔120, 70↔140). One bar of the half-time song equals two bars of the other. Count phrases accordingly (4 bars at 60 = 8 bars at 120). — Source: https://digitaldjtips.com/?p=2753810
- TIP: Examples are 156→78, and dubstep↔hip hop. — Source: https://www.digitaldjtips.com/7-insider-tips-making-exciting-tempo-changes-djing/
- [uncertain] The other DDJT article calls half/double "an extreme technique more suited to lounges, bars and the radio than a dancefloor", while the half/double article calls it a favourite trick. — Source: https://www.digitaldjtips.com/how-to-change-tempo-dj-sets/
- TIP (search-only): 174 DnB and 87 hip hop lock together without repitching. Listeners hear a change of feel, not of BPM. Halftime-genre tracks sit at 160–175 on the grid but feel like 80–87. — Source: https://www.mixgraph.io/tools/half-time-double-time (commercial tool page; 87↔174 is not in any DDJT page I fetched)
- DON'T trust BPM analysis blindly. Detectors can misread octaves (half or double). Verify by kick pattern. — Source (search-only): https://www.mixgraph.io/tools/half-time-double-time ; djay user reports of inconsistent half/double handling: https://community.algoriddim.com/t/inconsistent-handling-of-half-double-bpm-mixing-in-djay/35234

### A7. Sync debate
- FACT: Sync only keeps beats together "most of the time". It can't choose tracks, time transitions, or set EQ. It needs a perfect beatgrid and steady tempo. Live-drummed 70s disco and old analog house often won't sync. "I won't tell anyone not to use sync, but I will tell everyone not to rely on it." — Source: https://www.digitaldjtips.com/your-questions-why-is-sync-a-dirty-word/
- DO: Use sync when grids are good and tempo is steady, and when monitoring is poor. — Source: https://www.digitaldjtips.com/your-questions-why-is-sync-a-dirty-word/
- FACT: Pros: sync frees attention for selection, FX, and 3–4 deck work. Cons: wrong beatgrids and drift; older or live recordings don't fit grids. "Technology is only as reliable as the information it receives." A reader poll was split 46% no / 43% yes. — Source: https://www.mixcloud.com/blog/2026/03/25/should-djs-be-using-the-sync-button
- DO (implication for AI DJ): Validate beatgrids and detect variable-tempo tracks before trusting auto-sync. When sync fails on a bad grid it "confidently plays two tracks out of time". — Source (search-only): https://djclass.net/learn/when-to-use-sync
- [uncertain] Whether sync is "cheating" is opinion. Sources agree only that learning manual beatmatching is worthwhile as a fallback.

## 3. Harmonic mixing

### B1. Notation
- FACT: Camelot uses 1–12 with A for minor and B for major. Neighbouring numbers are a perfect fifth apart. — Source: https://blog.dubspot.com/harmonic-mixing-w-dj-endo-part-1
- FACT (search-only): Open Key (Traktor) maps one-to-one with a shifted start. 8A (A minor) = 1m, 8B (C major) = 1d, 9A = 2m. m = minor, d = major. — Source: https://forum.djtechtools.com/t/camelot-wheel-using-traktors-new-open-key-notation/53772
- Derived: OpenKey number = ((Camelot − 8) mod 12) + 1, with A→m and B→d. This is checked only against the examples above.

### B2. Compatible ("safe") moves
- DO: Use the safe moves from 8A: 8A (same key), 7A/9A (±1, same letter), 8B (same number, switch letter). The wheel "is a guide, not a rulebook". — Source: https://mixedinkey.com/workflows/how-to-use-the-camelot-wheel/
- FACT: +1 clockwise (up a fifth) "adds energy and brightness". −1 counterclockwise "releases energy". Relative major/minor share all 7 notes, and fifths share 6 of 7. — Source: https://blog.dubspot.com/harmonic-mixing-w-dj-endo-part-1
- TIP: Repeating the same key ("Power Block", 8A→8A→8A) works best with cue points that skip long intros. — Source: https://mixedinkey.com/workflows/how-to-use-the-camelot-wheel/

### B3. Energy boost / key-change moves
- DO: Energy Boost is +2 on the same letter (8A→10A, a whole tone up). Use it in moderation, when the room is ready for a lift. — Source: https://mixedinkey.com/workflows/how-to-use-the-camelot-wheel/
- FACT: MIK's book defines an energy boost as a move one or two semitones higher. +7 on Camelot = +1 semitone, and +2 = +2 semitones. "Going from C to D (two semitones) is the best mix." Mix a boost quickly "because the melodies will clash". If the floor is already packed, don't change the plan. — Source: https://mixedinkey.com/Book/Use-Advanced-Harmonic-Mixing-Techniques/
- TIP: Other MIK moves:
  - Jaws Mix (−5, 8A→3A): dramatic, use sparingly at peaks or breakdowns.
  - Pay Attention Mix (−3 / +9, 8A→5A): use when the set feels predictable.
  - Source: https://mixedinkey.com/workflows/how-to-use-the-camelot-wheel/
- TIP: "A key-number jump alone does not guarantee a more energetic mix." Compare an advanced move against a smoother route on the actual phrases. — Source: https://mixedinkey.com/wiki/how-harmonic-mixing-improves-your-dj-sets/
- [uncertain] The +7 (semitone) and +2 (whole tone) moves are not a contradiction. They are different sizes of the same "boost" idea. But MIK's current workflow page lists only +2, while the older Book lists both and calls +2 "the best" and safer. A search snippet attributed "no more than one or two boosts an hour" to MIK's wiki, but the fetched page did not contain it. Treat that frequency figure as unverified.

### B4. Moves to avoid
- DON'T: Don't mix diagonally across the wheel, e.g. 8B→7A ("dissonant intervals"). — Source: https://mixedinkey.com/Book/Use-Advanced-Harmonic-Mixing-Techniques/ and https://www.skilzdjacademy.com/post/2015-4-22-advanced-harmonic-mixing-techniques
- DON'T: Don't overlap tritone-distant keys (6 apart, e.g. 8A vs 2A). "Their melodies and chords will fight every time." — Source: https://blog.dubspot.com/harmonic-mixing-w-dj-endo-part-1
- DON'T: Don't do an energy drop (−2) mid-set. It signals the end of the set. — Source: https://mixedinkey.com/Book/Use-Advanced-Harmonic-Mixing-Techniques/
- DON'T: Don't layer two vocals ("risky no matter the key"). Don't let vocals or busy leads compete during a blend. — Source: https://blog.dubspot.com/harmonic-mixing-w-dj-endo-part-1 and https://mixedinkey.com/workflows/avoid-clashing-keys-in-a-dj-mix/
- TIP: The nastiest clashes are in bass and low-mid frequencies, so EQ the lows carefully during blends. — Source: https://www.skilzdjacademy.com/post/2015-4-22-advanced-harmonic-mixing-techniques
- DON'T: Don't run a novice-length long blend on non-matching keys. It produces "the key clash from hell". — Source: https://djtechtools.com/2010/03/23/to-key-or-not-to-key

### B5. Tempo change without keylock moves key
- FACT (derived math, consistent with sources): One semitone = ×2^(1/12) = +5.95% speed. Down one semitone = −5.61%. So ±6% is about one semitone. Calculator figures: +8% ≈ +1.34 semitones, +12% ≈ +2 semitones. — Source: https://www.mixgraph.io/tools/pitch-tempo (search-only) ; https://www.digitaldjtips.com/keylocking-dj-beginners/ ("each 6% change in tempo shifts the pitch by one semitone")
- DO: Without keylock, a +6% pitch moves the track's key +7 on Camelot, and −6% moves it −7 (= +5). — Source: https://forum.djtechtools.com/t/how-much-pitch-change-til-the-key-changes/47099
- TIP: Under about ±3%, a track is perceived nearer its original key. Past 3% it drifts toward the next semitone. One poster suggests staying under about ±2.1% for in-key mixing without keylock. — Source: https://forum.djtechtools.com/t/how-much-pitch-change-til-the-key-changes/47099
- DON'T: Don't assume keylock fixes key compatibility. It only preserves the original key, so the tracks must already be compatible. — Source (search-only): https://forum.djtechtools.com/t/mixing-in-key-basic-questions/48259
- [uncertain] One poster says "±6% is exactly one whole key". It is actually ~5.95%, and a "semitone", not a whole tone. Treat forum phrasing loosely.

### B6. Drums-only sections
- DO: When keys are incompatible, mix during sections with fewer melodic elements and use drums-only sections. For distant keys, cut quickly. — Source: https://mixedinkey.com/workflows/avoid-clashing-keys-in-a-dj-mix/
- TIP: Bring percussion in first, then swap basslines at a phrase boundary and let the new melody take over gradually. — Source: https://mixedinkey.com/wiki/how-harmonic-mixing-improves-your-dj-sets/
- FACT: Mixing in drum breaks is "a clean, fail-proof method" that avoids clashes but "leaves a lot of magic moments on the table". — Source: https://www.skilzdjacademy.com/post/2015-4-22-advanced-harmonic-mixing-techniques
- FACT: Harmonic rules apply only when both overlapping segments have melodic content. "Atonal segments" can be mixed freely. — Source: https://forum.djtechtools.com/t/harmonic-mixing-am-i-missing-something/32958 (poster "Camelot")
- [uncertain] A 2011 Ableton forum poster argues that anything except white noise and the shortest clicks is pitched (tuned kicks, toms, 808s). So "drums-only" is not automatically key-neutral. — Source (search-only): https://forum.ableton.com/viewtopic.php?p=1309105 . Practical reading: tuned or long kicks and 808s still carry pitch.

### B7. Critiques and limits of strict harmonic mixing
- FACT: Key mixing is "one tool". The next record "has to be the right one first and foremost", and a key match is "a bonus". Armin van Buuren reportedly uses it only when planned tracks happen to match.
  - Genre fit: suits house, pop, R&B, and especially trance (pads, strings). Less suited to rock and live drummers.
  - Key detection was about 60% accurate in the author's 2010 tests [dated].
  - Source: https://djtechtools.com/2010/03/23/to-key-or-not-to-key
- DON'T: Don't become "addicted" to key matches. Sets "get stale". Have chunks of the set where you ignore key, and sort by genre and BPM too. — Source: https://www.digitaldjtips.com/to-mix-in-key-or-not/
- FACT: Forum critics:
  - "restricted my sets… missing amazing mixes"
  - "insanely limiting"
  - same key "doesn't mean they won't clash"
  - "the detection software isn't all that"
  - Defenders say it filters large libraries and enables instant mashups.
  - Source: https://forum.djtechtools.com/t/harmonic-mixing-am-i-missing-something/32958
- FACT: Compatible keys are necessary but not sufficient. Check energy, texture, BPM, and arrangement too. Auto-detection struggles with relative major/minor, modal tracks, acapellas, and mid-song key changes. "trust your ears more than the metadata". — Source: https://blog.dubspot.com/harmonic-mixing-w-dj-endo-part-1 and https://mixedinkey.com/workflows/how-to-use-the-camelot-wheel/
- TIP: Harmonic mixing enables longer blends. "Using this method, you can run the mixes for much longer." — Source: https://djtechtools.com/2010/03/23/to-key-or-not-to-key
- TIP: A requested song that doesn't match can be held and played later when the key lines up. — Source: https://www.digitaldjtips.com/4-ways-harmonic-mixing-can-rescue-your-dj-sets/
- Note: Mixed In Key sells key-detection software, so its framing may be promotional (flagged in search results).

## 4. EQ technique during transitions

### A1. The bass swap (core rule)
- DO: Run only one bassline/kick at full low EQ at any time. Cut the incoming track's LOW fully before bringing in its fader, so only its mids and highs layer over the playing track. Source: https://violetrecording.com/how-to-eq-mix-as-a-dj/ ; https://www.setflow.app/blog/dj-transitions-how-to-mix-between-songs
- DO: Use this sequence: (1) beatmatch and phrase-align, (2) incoming LOW fully down, (3) raise the incoming channel fader (mids and highs only), (4) at a phrase point cut the outgoing LOW and restore the incoming LOW, (5) pull out the outgoing track's remaining level. Source: https://violetrecording.com/how-to-eq-mix-as-a-dj/
- DO: Swap on a phrase boundary, at the start of a new 8, 16 or 32-bar section, timed to the downbeat. Source: https://violetrecording.com/how-to-eq-mix-as-a-dj/ ; https://www.setflow.app/blog/dj-transitions-how-to-mix-between-songs ("On the downbeat of a new phrase... cut A's LOW and bring up B's LOW together")
- DON'T: Drop a bassline in the middle of a phrase. It "might have the effect of losing your audience's attention." Source: https://djcoursesonline.com/dj-blog/2018/6/26/the-performance-approach-to-eqing-2
- TIP: Bass re-entry after a cut is "almost always going to be an increment of 8 bars" (16, 32 or 48 are common). Source: https://djcoursesonline.com/dj-blog/2018/6/26/the-performance-approach-to-eqing-2
- TIP: A breakdown where the outgoing track's bass drops out is a natural swap point. Source: https://violetrecording.com/how-to-eq-mix-as-a-dj/
- DON'T: Let a double-kick overlap last "a second or two". That counts as too long. Source: https://violetrecording.com/how-to-eq-mix-as-a-dj/
- TIP (why): Bass overlap "causes the kick drum to double up", which can make the beat distort or wobble (forum user Sambo). Source: https://forum.djtechtools.com/t/question-from-a-newb-on-mixing-technique/52734
- DO: Hand off the low end rather than running two bass-heavy sections at full level. Two full-range tracks overlapping can overload the bus or master. Source: https://virtualdj.com/articles/what-causes-dj-clipping

### A2. How fast the swap is: instant vs gradual **[uncertain: sources disagree; genre-dependent]**
- Instant camp: "As soon as Track B's bass is present, make sure Track A's bass is completely gone." Source: https://dj.studio/blog/dj-eqmixing
- Instant camp: Lows go "fully down on one track and fully up on the other"; a half-cut leaves the low end smeared. Source: https://violetrecording.com/how-to-eq-mix-as-a-dj/
- Instant camp: In the "EQ swap" style, bass is "instantly swapped" on a phrase change, highs swap instantly at the start of a 4-bar section, and mids at the start of the next 4-bar section. Source: https://wearecrossfader.co.uk/blog/3-ways-to-mix-house-music/
- Gradual camp: In a "seamless blend", highs and mids each swap over about 4 bars, top-down, and "the bass swap happens over 8-16 bars or an entire phrase." Source: https://wearecrossfader.co.uk/blog/3-ways-to-mix-house-music/
- Gradual camp: If the incoming bass is weaker than the outgoing one, fade the outgoing LOW down gradually while raising the incoming LOW instead of swapping instantly, so the energy isn't lost. Source: https://homedjstudio.com/dj-eqing/
- Genre note: Hard swaps are "not very common" in EDM, deep house, progressive house and trance. Those genres usually crossfade the bass slowly over intro/outro, or cut A's bass fully, let A's mids/highs carry, then bring in B's bass. For a more energetic entry, shorten the gap between the bass cut and the bass drop. Source: https://djcoursesonline.com/dj-blog/2018/6/26/the-performance-approach-to-eqing-2
- TIP: Give a heavier incoming bass "a beat or two" so the floor feels the lift. Source: https://violetrecording.com/how-to-eq-mix-as-a-dj/
- Forum view: "some songs will tend to make you eq faster and some you can take your time" (sicnarf033). Source: https://forum.djtechtools.com/t/question-from-a-newb-on-mixing-technique/52734
- **[uncertain]** Partial cuts: homedjstudio says "never sharply cut an EQ to say 50%" and recommends a gradual fade or a full kill; violetrecording says don't ride the low partway. Gradual swaps by definition pass through partial positions, so read this as "don't park at 50%", not "never move through it".

### A3. Mids (vocals, leads)
- DO: When the incoming vocal enters, lower the outgoing track's MID. "Don't let two lead vocalists sing over each other." Source: https://dj.studio/blog/dj-eqmixing
- TIP: "A small mid-EQ reduction on one deck often makes the blend clearer than lowering the whole channel." Source: https://virtualdj.com/articles/how-to-balance-dj-levels
- TIP: Mids on both channels can often run near full in EDM. If the outgoing melody dominates, dip its mids a little. Source: https://homedjstudio.com/dj-eqing/
- DON'T: Rely on killing mids to remove a vocal. "Cutting the mid-EQ will not remove the vocal elements from the song", and an outright mid kill "is not as effective as a bass flip." Choose tracks and entry points instead. Source: https://homedjstudio.com/dj-eqing/
- TIP: In a layered mix, dip deck 1's mids slightly when deck 2 drops in, and lower deck 1's volume by about a third before removing it at the next phrase change. Source: https://wearecrossfader.co.uk/blog/3-ways-to-mix-house-music/
- TIP: Mids and highs are "more forgiving when overlapped" than lows. Source: https://violetrecording.com/how-to-eq-mix-as-a-dj/

### A4. Highs / hi-hats
- DO: Bring the incoming track in highs-first: LOW and MID fully down, HIGH at about 11 to 12 o'clock, raise the fader so only hats and cymbals layer in, then trade the MIDs (raise B, lower A), then the LOWs. Source: https://dj.studio/blog/dj-eqmixing
- TIP: "You can often drop in the high end of an incoming track without too many issues", because hats sound like a new layer. Source: https://homedjstudio.com/dj-eqing/
- DON'T: Instant-kill the outgoing highs mid-phrase. "An instant kill on this EQ will be very noticeable." Fade them, or kill them at a structural change (break, chorus). Source: https://homedjstudio.com/dj-eqing/
- DON'T: Cut the same band on both channels at once (for example both HIGHs at 0%). Source: https://homedjstudio.com/dj-eqing/
- TIP: Keep the summed level of matching bands near 100% (for example ch1 mids at 70% with ch2 mids at 30%). The author calls this "not set in stone." Source: https://homedjstudio.com/dj-eqing/
- Alternative order (forum): kill highs and mids on B, slowly trade the lows first, then swap highs and mids (DJ_JCohh). Another poster raises B's mids while lowering A's and fades A out "when all of your EQs are even" (DJKyleHughes). Source: https://forum.djtechtools.com/t/question-from-a-newb-on-mixing-technique/52734

### A5. Cut, don't boost
- DO: "Take away, don't add." Pushing EQ up overrides the gain you set, "pushing your signal into the red without even knowing it", and "Add a second track and the problem compounds fast." Source: https://www.digitaldjtips.com/big-eq-trap-new-djs/
- DO: 12 o'clock is neutral (0 dB). "You should almost never boost an EQ past 1 o'clock." To make an element stand out, cut the other bands instead. Source: https://dj.studio/blog/dj-eqmixing
- DO: Boosts consume headroom, and bass boosts most of all. Cutting creates room. Source: https://virtualdj.com/articles/what-causes-dj-clipping
- TIP: Cut mids and highs rather than boosting bass, then raise the overall gain back to 0 dB. Source: https://www.digitaldjtips.com/a-practical-guide-to-volume-settings-for-djs/
- DON'T: Let EQ creep. After pushing a band past neutral, bring it back toward neutral, or each following track needs more boost and you end up clipping. Source: https://homedjstudio.com/dj-eqing/
- DON'T: Boost high and mid EQ to make up for perceived top-end loss late in the night. With modern, tightly processed dance music it is unnecessary. Source: https://djtechtools.com/2015/01/25/what-you-need-to-know-about-protect-your-hearing
- **[uncertain]** How strict the rule is: homedjstudio allows a small boost ("nudge it up if it sounds okay as long as you stay away from the red"), while Digital DJ Tips and the venue advice in the DDJT reader Q&A say cut only.

### A6. Isolator vs EQ (full kill vs -26 dB)
- FACT: The Pioneer DJM-900NXS2 channel EQ/ISO has a switch: "[ISOLATOR]: Functions as an isolator. [EQ]: The equalizer function is set." EQ range is 26 dB cut to +6 dB (HI 30 kHz, MID 1 kHz, LOW 20 Hz; the minus sign was lost in the text extraction). Source: https://manualsnet.com/pioneer/djm-900nxs2
- **[uncertain]** DJM-900NXS2 isolator kill depth: some retail spec listings say "-∞ ~ +6 dB" and others say "-8 ~ +6 dB" (search snippets: scan.co.uk, djcenter.ee, pioneermalaysia.com). The official manual page fetched did not state it.
- FACT: The Pioneer DJM-V10 spec lists the channel EQ as "[Hi/Low] -∞ ~ +6 dB / [Hi Mid/Low Mid] -26 dB ~ +6 dB" (search snippet, thedjhookup.com retailer spec). So on that mixer the outer bands are full kills and the mids are not.
- TIP: Some mixers and software fully kill a band at minimum and others only attenuate. Check which you have before relying on a kill for the swap. Source: https://violetrecording.com/how-to-eq-mix-as-a-dj/
- FACT: Classic standalone or master isolators (E&S, Pioneer master isolators) are "generally not used for the purposes of mixing, but instead to shape the sound and add color." They cover a wider range (E&S X3004 bass 10 to 300 Hz vs DJM-800 bass 10 to 100 Hz), so a bass roll-off "takes out much more of the bass." Joe Claussell, Theo Parrish and Derrick May use them as performance tools. Don't overuse them; know "when to let a track rest." Source: https://djtechtools.com/2011/12/11/an-introduction-to-mixing-with-dj-isolator-mixers
- TIP: In Traktor's external mixing mode, NI says to use the Classic EQ, not Z ISO: "Do not choose the type Z ISO since this EQ model alters the original sound quality." Source: https://support.native-instruments.com/support/solutions/articles/69000879489-digital-djing-and-sound-quality-handling-levels-in-traktor
- **[uncertain]** Which mode sounds better is a matter of taste. A DJTT forum thread on the DJM-750MK2 has users split between isolator mode and normal EQ (search snippet only, not fetched: https://forum.djtechtools.com/t/djm-eq-curve/76660).

### A7. Filters (HPF/LPF) vs EQ
- TIP: You can "try using the high pass filter instead" of the low-EQ cut. It "can give you a similar effect but with a different sound." Filters are especially useful in extended build-ups and breakdowns. Source: https://www.digitaldjtips.com/do-you-know-how-to-use-these-3-essential-dj-effects/
- DON'T: Overuse the filter. "Since it's so easy to use, it's also one of the easiest to overuse." Less is more. Source: https://www.digitaldjtips.com/do-you-know-how-to-use-these-3-essential-dj-effects/
- TIP: Some DJs put a low-pass on the outgoing track and a high-pass on the incoming one for a smoother sweep. No cutoff values are given. Source: https://dj.studio/blog/dj-eqmixing
- TIP: In a filter fade, sweep a high-pass to thin A out while B opens up underneath. Source: https://www.setflow.app/blog/dj-transitions-how-to-mix-between-songs
- TIP: For tension, high-pass the low end out during a breakdown and drop it back in on an 8-bar multiple. Source: https://djcoursesonline.com/dj-blog/2018/6/26/the-performance-approach-to-eqing-2
- TIP (forum): One DJ swaps basslines with filters (LPF one track so only its bass remains, HPF the other), saying a filter gives an adjustable crossover point where a fixed EQ doesn't. He loops the bass track for 4 or 8 beats, or up to 32 if the grid is stable (soundinmotiondj). Source: https://forum.djtechtools.com/t/question-from-a-newb-on-mixing-technique/52734
- FACT: Filters remove everything below or above a movable cutoff, while EQ attenuates fixed bands. Filters are "more precise... but also more extreme" (search snippet attributed to the MusicRadar "5 essential EQ & filter tricks for DJs" article; the page body would not load in WebFetch: https://www.musicradar.com/news/eq-and-filter-tricks-for-djs).
- TIP: Hi-res filter sweeps with high resonance can add level, so watch the meters. Source: https://virtualdj.com/articles/what-causes-dj-clipping

## 5. Transition types and when each fits

### A1. Long blend / EQ blend / bass swap
- DO: Pull the incoming track's LOW EQ fully down before opening its fader; bring it in on a phrase; at the next phrase swap the lows (incoming up, outgoing down); then fade the outgoing. Blend length 8 or 16 bars. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- DO: Eight-bar bass-swap transition with the swap at bar 4. — Source: https://www.digitaldjtips.com/?p=2799229
- TIP: Long blend = 16-32 bars; bring incoming in quietly in a rhythmic section, raise it while lowering outgoing, swap bass in one clean move. Fits compatible keys (same/adjacent Camelot) and similar energy; avoid with clashing keys, big energy gaps, or two prominent vocals. If keys clash, bail out rather than wait. — Source: https://www.mixgraph.io/learn/dj-transition-techniques
- TIP (techno slow EQ blend, worked example at 134 BPM): incoming starts with all EQs killed; MID up to centre over ~16 bars; trade HIs over ~6 bars; swap LOWs over ~3 bars; final fade ~8 bars. Whole blend runs several minutes using only faders + EQ. — Source: https://wearecrossfader.co.uk/blog/mix-like-a-techno-dj-3-ways-to-mix-techno/
- DON'T: Boost both bass controls past centre; the aim is replacement, not added weight. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- TIP: For long gentle house mixes, an alternative is full-frequency mixing: balance with EQ and ride the volume faders, without EQ swaps/full kills. EQ does not fix key clashes. — Source: https://djtechtools.com/2012/03/11/eq-critical-dj-techniques-theory/
- TIP: House/tech blend: choose tracks with strong basslines, no vocals, harmonically compatible; on track 1's final drop trigger track 2's hot cue (beat-jump back 32 beats from its drop to find the cue), realign after one phrase, bring it in bass-cut, HPF track 1, restore track 2's low EQ on its drop, then mix out track 1. — Source: https://wearecrossfader.co.uk/blog/how-pro-djs-mix-house-tech-how-its-done/
- Fits: house/techno/4x4 genres with strong kick + bassline. Doesn't fit: two vocals, clashing keys (sources above).

### A2. Quick cut / slam cut on the one
- DO: Cue incoming on the first beat of a recognisable section; match gain in headphones; count the outgoing's final phrase; on the next "one" close A and open B simultaneously. Length: 1 beat, no overlap. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- TIP: Fits hip-hop, pop, open-format, large BPM changes, moments needing impact. Doesn't fit long smooth blends. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- TIP: Fits locked BPMs with mismatched keys, or a deliberate energy shift; avoid interrupting a room in a continuous hypnotic groove. — Source: https://www.mixgraph.io/learn/dj-transition-techniques
- TIP (stop/start variant): stop the old track dead and start the next one; works when the new track opens with something recognisable/dramatic, otherwise it feels flat. — Source: https://www.digitaldjtips.com/?p=2799229
- TIP: Pioneer DJ's DDJ-400 tutorial series (DJ Ravine) teaches the drop mix as setting the cue on the first beat of a bar then moving the crossfader. — Source: https://www.pioneerdj.com/en/news/2019/ddj-400-dj-controller-mixing-technique-tutorials/ (search snippet only)

### A3. Echo out (echo/delay, echo freeze, then cut)
- DO: On the outgoing track's final word/hit, engage a 1/2- or 1-beat tempo-synced echo, close A's fader while the tail continues, start B on the next downbeat, turn the echo off before it crowds B. Keep wet/dry modest; avoid a full-volume feedback spiral. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- DO: For transitions use 1/2-beat or 1-beat delay times with wet/dry around 30-40%. — Source: https://www.digitaldjtips.com/do-you-know-how-to-use-these-3-essential-dj-effects/
- TIP: Crossfader's genre-mixing guide sets the echo to 1 beat, activates it on the last beat of the outgoing track, and closes the fader after the first beat. — Source: https://wearecrossfader.co.uk/blog/how-to-mix-any-genre-in-three-easy-steps/ (search snippet only)
- TIP: Engage the delay on the last beat you want repeated, pull the channel fader down immediately, let the tail run ~2-4 bars while the incoming comes up underneath. DON'T engage mid-phrase (repeats something unresolved), DON'T leave the channel up (dry layers over its echo), DON'T use unsynced delay. Fits when the two records share nothing (tempo/key) or the outgoing ends cold. — Source: https://www.mixgraph.io/glossary/echo-out
- TIP: Deselect the low band on echo/ping-pong/spiral (DJM-900NXS2 Beat FX band select) for a cleaner output; echoing lows gets overwhelming. — Source: https://djtechtools.com/amp/2016/04/04/3-techniques-pioneer-djm-900nxs2s-eq-effects/
- TIP: Cut lows on heavy delay/reverb ("low end reverb tends to sound really muddy"); avoid delay on the kick drum. — Source: https://djcoursesonline.com/dj-blog/2018/7/9/getting-dj-effects-to-work
- TIP: Jazzy Jeff uses echo out often because it "allows for smooth transitions, especially at different BPMs." — Source: https://news.djcity.com/how-to-improve-your-echo-out-transitions/
- TIP: Echo freeze is a fast way to make the outgoing track disappear when rescuing a bad mix. — Source: https://www.digitaldjtips.com/5-tricks-to-recover-from-a-trainwreck/
- TIP: Varying echo beat values (1/8, 1/4, 1/2, 3/4) on a pre-breakdown synth line makes it "bounce around" — a creative use beyond the exit. — Source: https://www.digitaldjtips.com/how-to-use-echo-when-djing/
- [uncertain] Beat value: Digital DJ Tips / digitaldjpool say 1/2 or 1 beat; mixgraph says quarter or eighth note; digitaldjpool quotes Native Instruments as listing 1/16, 1/4, 1/2 as common. 3/4-beat (dotted-eighth) echo appears in Digital DJ Tips' creative demo and in forum talk (djay/VirtualDJ users) but no source gives it as the standard echo-out value. No fetched source gives a numeric feedback value.
- [uncertain] When it fits: mixgraph says avoid echo out at peak energy because it temporarily deflates the room; Jazzy Jeff (DJcity) uses it often. Digital DJ Tips ("Stop Using Echo Out") calls it "a dead end" because once triggered "you've lost control of it" and recommends a manually controlled alternative. — Sources: https://www.mixgraph.io/learn/dj-transition-techniques , https://www.digitaldjtips.com/stop-using-echo-out/

### A4. Filter sweep (HPF out / LPF in)
- DO: Bring B in quietly on phrase with bass reduced; over 8 bars turn A's filter toward high-pass; swap basslines as A thins; drop A's fader before the filter sounds harsh; reset filter to centre before loading the next track. HPF keeps energy, LPF feels like the sound receding. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- TIP: The HPF can replace cutting bass with EQ in a transition; also adds tension in extended build-ups/breakdowns. "Less is more" — use sparingly. — Source: https://www.digitaldjtips.com/do-you-know-how-to-use-these-3-essential-dj-effects/
- TIP: Alternative layout: LPF closes on the outgoing (highs then mids gone, kick/sub left) while HPF opens on the incoming (lows arrive last). Fits different textures/energy levels; DON'T use for every transition — the crowd starts hearing the technique. — Source: https://www.mixgraph.io/learn/dj-transition-techniques
- DO: Return the filter knob to 12 o'clock before bringing in the next track on that channel. — Source: https://www.digitaldjtips.com/5-tricks-to-recover-from-a-trainwreck/
- [uncertain] Direction: digitaldjpool puts HPF on the outgoing; mixgraph puts LPF on the outgoing and HPF on the incoming. Both are presented as valid.

### A5. Loop roll / beat roll (shrinking loops)
- DO: Start from a loop (example 4 beats) and halve at regular intervals: 4 → 2 → 1 → 1/2 beat "and so on" for a climactic build before a drop. Hard to master; poor timing = trainwreck; use sparingly. — Source: https://homedjstudio.com/dj-loops/
- DO (loop tightening into a swap): line up both tracks so the drops coincide; just before the drop put a 1-beat loop on the outgoing; shorten it progressively; add reverb/echo; cut the loop as the incoming drop lands. Works on a stand-alone sound (vocal, drum hit, synth). The silence after the cut makes the new drop hit harder. — Source: https://wearecrossfader.co.uk/blog/how-to-mix-edm/
- TIP (loop and build): loop 4 or 8 beats in a rhythmic section, layer rising filter, more reverb, white noise; release the loop on a strong downbeat and kill the outgoing. Match build intensity to the payoff; an unjustified build is an anticlimax. — Source: https://www.mixgraph.io/learn/dj-transition-techniques
- TIP: Use roll/slip mode so the track keeps running underneath and releases back on grid. — Source: https://www.mixgraph.io/glossary/loop-roll (search snippet only)
- TIP (loop blend to extend short intros/outros): loop a clean 4- or 8-beat section with no vocals; loop sizes 1/2/4/8/16/32 beats; exit on a phrase boundary. If the loop is noticeable after the second repeat, pick a less melodic section. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- [uncertain] The request's exact 1 → 1/2 → 1/4 → 1/8 sequence: sources describe "halve each step" (homedjstudio from 4 beats; Crossfader from 1 beat) but no fetched source prescribes how many bars before the drop to start or how long each step lasts.

### A6. Drop swap (outgoing build → incoming drop)
- DO: Play both breakdowns together, in phrase; build tension; at the drop kill the first track completely and let the second take over; optional vocal stabs/FX from track 1 to smooth it. If breakdowns differ in length the drops won't sync. Use it to surprise the crowd. — Source: https://wearecrossfader.co.uk/blog/how-to-mix-edm/
- DO: Hot cue exactly on the incoming drop; phrase both so drops would coincide; cut, don't blend. A mistimed drop swap "is worse than no transition at all"; missing by one beat is obvious. Best for bass music, big-room, trance; wasted on gradually building music. Only one drop is heard, so no harmonic clash risk. — Source: https://www.mixgraph.io/glossary/drop-swap
- TIP (build-and-drop for tempo changes): no BPM relationship needed (e.g. 120→72, 80→140) — cue on the incoming drop, timing depends on phrasing. — Source: https://dj.studio/blog/dj-tempo-change-techniques
- TIP (techno version): swap the lows exactly where the outgoing has a mini-breakdown so the incoming bass lands on the drop. — Source: https://wearecrossfader.co.uk/blog/mix-like-a-techno-dj-3-ways-to-mix-techno/

### A7. Double drop (two drops together)
- DO: Pick tracks whose drops work together (match BPM and key; contrast helps — e.g. 4x4 bass-heavy + syncopated mid/high track); set cues 8, 16 or 32 bars before each drop; loop to sync if build-ups differ. — Source: https://www.musicianwave.com/what-is-a-double-drop/
- DO: During the build bring in highs first and hold back lows; on the drop keep only the strongest bassline at full LOW and cut LOW on the other to avoid phase cancellation. — Source: https://www.musicianwave.com/what-is-a-double-drop/
- DON'T: Play two drops at full low-end; unsynced double drops "can sound downright awful"; use selectively so it doesn't sound gimmicky. Associated with drum & bass (Andy C). — Source: https://www.musicianwave.com/what-is-a-double-drop/
- TIP: A DnB forum poster says the usual approach is to drop the incoming's first drop against the playing track's second drop, for more line-up time. — Source: https://dnbforum.com/threads/meaning-of-double-dropping.30255/post-152050 (search snippet only)

### A8. Spinback / brake / power-down / backspin
- DO: Prepare B at a recognisable first beat; trigger spinback/brake on the final beat of A's phrase; close A before the effect turns to noise; drop B on the next "one". Fits high-energy open-format changes, throwbacks, big BPM jumps; not long smooth house blends. Theatrical — use sparingly; record several lengths and keep the shortest that still reads. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- TIP: Brake length: a quarter bar reads as a stutter, two bars reads as a power cut. Shorter for faster material. Start on a downbeat with the next record already playing underneath, otherwise the room gets "a silence it did not ask for." — Source: https://www.mixgraph.io/glossary/brake
- TIP (setup): Serato/Rekordbox brake stop-time dial around "10 o'clock" stops within about a beat; on CDJ-2000-type players the upper knob sets brake speed, keep start speed far left. — Source: https://wearecrossfader.co.uk/blog/vinyl-brake-tricks-did-you-know/
- TIP: A vinyl brake on the final stab of a looped vocal is "particularly effective". — Source: https://wearecrossfader.co.uk/blog/how-to-mix-edm/
- TIP: Spinback or cutting power to a vinyl deck is a sparing rescue for a bad mix. — Source: https://www.digitaldjtips.com/5-tricks-to-recover-from-a-trainwreck/
- TIP: Rekordbox Release FX include Vinyl Brake, Echo and Backspin; beat FX action time choices 1/2/4/8 beats. — Source: https://www.elephorm.com/formation/maitriser-rekordbox-7/maitriser-le-panneau-deffets-dans-rekordbox-mode-performance (search snippet only)

### A9. Acapella over instrumental
- DO: Pair the acapella with an instrumental in the same or compatible key ("off-key acapellas usually sounds terrible"); copy BPM and beatgrid from the original track (software misreads acapella tempo); keep the instrumental within ~5 BPM of the acapella; start the vocal at an obvious structural point (breakdown, drop). — Source: https://www.digitaldjtips.com/how-to-dj-with-acapellas/
- TIP: Jam with hot cues on hooks/choruses, or 1-, 2- or 4-beat loops moved with loop move; acapella can bridge two instrumentals on a third deck. — Source: https://www.digitaldjtips.com/how-to-dj-with-acapellas/
- DON'T: Bring in an acapella that isn't in key or beatmatched (r/DJs commenter calls it embarrassing). — Source: https://lr.us.psf.lt/r/DJs/comments/1e4uc11/mistakes_during_dj_set/ (search snippet only)
- TIP: If the second song has a vocal, switch to its instrumental so vocals don't compete. — Source: https://mixedinkey.com/?p=29304 (search snippet only)

### A10. Reverb wash-out
- DO: Enable post-fader effect so the tail keeps ringing after the fader drops; e.g. reverb Dry/Wet ~50%, decay 10 s; bring in B, cut A, let the reverb overlay B until it decays. Cut lows on reverb. — Source: https://djcoursesonline.com/dj-blog/2018/7/9/getting-dj-effects-to-work
- TIP: For tempo changes, let the reverb tail off before bringing in a track at a different tempo. — Source: https://www.digitaldjtips.com/do-you-know-how-to-use-these-3-essential-dj-effects/
- TIP: Reverb on the last bar of the outgoing, take it down as the incoming kick lands, decay ~1-2 s, lows filtered. — Source: https://www.mixgraph.io/glossary/reverb (search snippet only)
- TIP: Reverb wash-outs suit transitions between different BPMs; rhythmic delay wash-outs suit beat-synced mixes. — Source: https://www.thomannmusic.com/blog/gear/the-5-most-important-dj-transitions/ (search snippet only; fetch returned 429)
- TIP (Engine DJ user report): drop the fader first, switch the reverb off only after the tail fades, or the tail cuts abruptly. — Source: https://community.enginedj.com/t/reverb-freeze-mode/14679 (search snippet only)
- [uncertain] Decay length: djcoursesonline example 10 s vs mixgraph ~1-2 s. Both are example settings, not standards.

### A11. Mixing in the breakdown
- TIP (breakdown swap): start the incoming intro under the outgoing breakdown, drop its beat once the breakdown resolves. Needs >= 8 bars of open space; 4-bar breakdowns are too short. Fits progressive house, melodic techno, trance with compatible harmony. — Source: https://www.mixgraph.io/learn/dj-transition-techniques
- TIP (breakdown crossover): bring track 2 in during track 1's sparse breakdown, silence track 1 before its beats return; works best harmonically mixed. — Source: https://dj.studio/blog/dj-tempo-change-techniques
- DON'T: Mix anything new over a breakdown; let it play through, bring the high-intensity section back, then mix into the next track's normal/high section. Don't go breakdown → breakdown, or high-intensity → intro. — Source: https://mixedinkey.com/book/control-the-energy-level-of-your-dj-sets/
- TIP: Club DJs skip long breakdowns with edits, cue points/loops, or by mixing into the next intro as the breakdown begins. — Source: https://forum.djtechtools.com/t/how-to-dj-without-too-many-breakdowns/77284
- [uncertain] Sources directly conflict: Mixed In Key says don't mix over breakdowns; mixgraph and DJ.Studio teach mixing in them; DJTT forum users skip them for floor energy. Likely genre-dependent (trance/progressive vs club tech house).

### A12. Tempo / genre-change transitions
- DO (half/double time): bring in a track at exactly half or double the BPM (160→80, 140→70, 80→160); align the first beat of the bar; prefer a quick cut over a long crossfade. — Source: https://dj.studio/blog/dj-tempo-change-techniques
- TIP: Other methods: speed up/slow down the playing track with the pitch fader toward the next BPM (controllers limit range), use a transition track (e.g. a "120 house to 140 techno" bridge), build-and-drop, key lock to change tempo without pitch change. — Source: https://dj.studio/blog/dj-tempo-change-techniques
- DO: Keep changes within ±5 BPM between tracks; make tempo adjustments during breaks, not choruses/drops. — Source: https://djcoursesonline.com/dj-blog/2021/8/2/3-common-mixing-mistakes
- TIP: Use echo out or spinback for large BPM changes; cut for hip-hop/open format. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- TIP: Echo out handles different BPMs smoothly (Jazzy Jeff). — Source: https://news.djcity.com/how-to-improve-your-echo-out-transitions/
- TIP: Forum suggestion to bridge 140+ → 128: go up to 150, to a 75 BPM track, then build back up; record-pool "transition" edits that change tempo internally. — Source: https://forum.djtechtools.com/t/switching-from-140-bpm-down-to-128-bpm-need-help/64330 (search snippet only)
- TIP: Gradual creep of 1-2 BPM per transition. — Source: https://digitaldjpool.com/blog/dj-bpm-guide/ (search snippet only)
- TIP: Tone-match across genres/eras with EQ (cut mids on older tracks, boost highs on vinyl). — Source: https://djtechtools.com/2012/03/11/eq-critical-dj-techniques-theory/
- DON'T: "Aggressive speed changing"; bridge large gaps with a third track or a tempo-change transition. — Source: https://dj.studio/blog/bad-dj-mixing-mistakes

## 6. Gain staging and avoiding clipping

### B1. Setting trim/gain and channel meters
- DO: Set levels in order, starting with everything at infinity (off) and EQs centred. (1) Channel gain: the track's average sits at 0 dB (the last green LED), with kick transients peaking +3 to +6 dB (orange). (2) Channel fader at max. (3) Master: average 0 dB, peaks +3 to +6 dB. (4) Amp: the same, or if it has no meters, raise it until the clip LED just flickers on transients, then back off until it stops. "Never let the levels go into the red." After that, only touch per-track gain. Source: https://www.digitaldjtips.com/a-practical-guide-to-volume-settings-for-djs/
- DO (Traktor): Peaks should "reach the orange area of the MAIN level meter, but never reach the red area (clipping occurs)." Source: https://support.native-instruments.com/support/solutions/articles/69000879489-digital-djing-and-sound-quality-handling-levels-in-traktor
- DO (djay, external mixer): The signal should stay mostly green and only occasionally reach orange. Source: https://help.algoriddim.com/topic/using-djay/understanding-headroom-gain-and-the-limiter-in-djay
- DO (Pioneer DJM-900NXS2 manual): "When the [CLIP] indicator blinks, adjust the [TRIM] control until the indicator goes out." Blinking means a higher input level would distort. Rapid blinking means the input is already distorted. Channel meters show level before the channel fader. Source: https://manualsnet.com/pioneer/djm-900nxs2
- DO: Raise gain until all the green bars light and bass notes hit orange, never red. At the speakers, aim for the first or second orange light on bass notes. Source: https://homedjstudio.com/gain-structure/
- DO: Set gain on the loudest usable section (drop, chorus), not the intro. Set the incoming track's gain before the transition, by meter and ear, not by matching knob positions between decks. Source: https://virtualdj.com/articles/how-to-balance-dj-levels ; https://virtualdj.com/articles/what-causes-dj-clipping
- DON'T: Use trim as a volume control. Gain can clip the channel even with the fader down, and pulling the fader doesn't fix internal clipping. "red should be an exception, not a destination." Source: https://virtualdj.com/articles/what-causes-dj-clipping
- DON'T: Crank software channel gains. "These are the easiest to distort." Source: https://djtechtools.com/2008/08/29/dont-crash-the-plane-follow-these-rules
- **[uncertain]** What the LEDs mean in dBFS: a DJTT forum user, quoting a mixer manual, says aim channels at 0 dB with +6 dB peaks (https://forum.djtechtools.com/t/xone-92-sound-levels/75344). Other forum users claim the top LED on Pioneer digital DJMs is the hard limit and the one below is about -10 dBFS, or that the top LED maxes out at -5.5 dBFS (search snippets only, unverified). The Pioneer manual fetched gives no dBFS calibration. The meter "0 dB" is a mixer-relative reference, not 0 dBFS, and the scale varies by mixer.

### B2. Matching loudness across tracks
- DO: Match track volumes with gain, not the channel fader: the fader "is not the tool for correcting wildly different track volumes." Match perceived energy at similar fader positions, not identical meter movement. Source: https://virtualdj.com/articles/how-to-balance-dj-levels
- DO: Louder, denser tracks need less gain. Quieter tracks get enough gain to match perceived loudness while keeping headroom. Source: https://virtualdj.com/articles/what-causes-dj-clipping
- **[uncertain]** Auto-gain: NI recommends disabling Traktor's Autogain because it "can cause unwanted clipping or limiting" (https://support.native-instruments.com/support/solutions/articles/69000879489-digital-djing-and-sound-quality-handling-levels-in-traktor). Algoriddim recommends djay's Auto Gain "for most users" (https://help.algoriddim.com/topic/using-djay/understanding-headroom-gain-and-the-limiter-in-djay). VirtualDJ calls auto-gain "a starting point, not a replacement for listening" (https://virtualdj.com/articles/how-to-balance-dj-levels).

### B3. Summing during blends
- FACT: "Two full tracks playing together will create more energy than either track alone." Bring the incoming track in gradually while watching the master meter, and reduce the outgoing track as the incoming one rises. Source: https://virtualdj.com/articles/how-to-balance-dj-levels ; https://virtualdj.com/articles/what-causes-dj-clipping
- DO: If the channels are clean but the master clips during transitions, reduce the combined level and manage the bass. Source: https://virtualdj.com/articles/what-causes-dj-clipping
- DO (Traktor internal mixing): Scale headroom with load. Use -3 dB for 2 decks, -6 dB for 2 decks with frequent FX/EQ/filter, -9 dB for more than 2 decks with FX, -13 dB for 4 decks plus Remix Decks. "The more components you add to the digital audio bus... the greater the headroom range should be." Keep MAIN at 0.0 dB all session. In external mode Traktor applies a fixed -3 dB per channel, so add +3 dB at the hardware trim. Source: https://support.native-instruments.com/support/solutions/articles/69000879489-digital-djing-and-sound-quality-handling-levels-in-traktor
- FACT (djay): Default headroom is 0 dB, with -6/-9 dB options for more margin and +3/+6 dB for more level ("use with caution"). Processing is floating point, so internal clipping doesn't happen and clipping only occurs at external outputs. The meters exclude the line fader, crossfader and post-fader FX, so they don't show the true final output. Source: https://help.algoriddim.com/topic/using-djay/understanding-headroom-gain-and-the-limiter-in-djay
- TIP: Keep the summed EQ of matching bands near 100% across the two decks (see A4). Source: https://homedjstudio.com/dj-eqing/

### B4. Master output, booth, never redline
- DO: Pick one master level that sounds good and leave it for the night. On a club mixer, keep the master and channel faders fully up. If you need more level, use the club mixer's channel gain, not the laptop master. Source: https://djtechtools.com/2008/08/29/dont-crash-the-plane-follow-these-rules
- DO: Set a conservative master at soundcheck. If the room needs more, the venue raises it at the amp or processor: "A controlled DJ signal can be turned up. A clipped signal cannot be repaired." Source: https://virtualdj.com/articles/how-to-balance-dj-levels ; https://virtualdj.com/articles/what-causes-dj-clipping
- DO: Turn down at the main amps first. Not enough volume calls for more amps and speakers, not more gain. Source: https://www.digitaldjtips.com/a-practical-guide-to-volume-settings-for-djs/
- DON'T: Push into the red. A Ministry of Sound engineer (cited by Digital DJ Tips): "Keep out of the red!" In good clubs the engineer cuts the level downstream, "so there is no gain for you in overall volume, but a definite loss in overall sound quality." If you must push, "turn them all up a little bit not one of them a lot!" Source: https://www.digitaldjtips.com/untitled/
- DON'T: Redline into a venue limiter. Pushing hot, already-compressed tracks into the limiter just chops the tops off. House limiters "hold the volume static while the audio signal itself is flattened and distorted." This is an opinion piece. Source: https://midnightrebels.com/why-redlining-dj-mixer-destroys-club-sound-system-dynamics/
- FACT: Digital gear has no headroom above 0 dBFS. Digital distortion "is not musical and sounds horrible!" and fatigues the audience. Source: https://www.digitaldjtips.com/a-practical-guide-to-volume-settings-for-djs/ ; https://homedjstudio.com/gain-structure/
- DO: Booth monitors "just loud enough to drown out the main speakers": turn them up slowly until just louder than the mains, then leave them. Source: https://djtechtools.com/2008/08/29/dont-crash-the-plane-follow-these-rules
- DO: Set levels for what the dancers hear. Turn the monitors off and listen from the floor. Source: https://djtechtools.com/2008/08/29/dont-crash-the-plane-follow-these-rules
- TIP: Lowering the volume "will make everyone pay attention, and create tension"; you "cant keep turning it up all night." Source: https://djtechtools.com/2008/08/29/dont-crash-the-plane-follow-these-rules
- TIP: Mark the maximum safe master position on the sound system so you never exceed it. Source: https://homedjstudio.com/gain-structure/
- TIP: Keep extra headroom for recording and streaming outputs, and watch their meters separately. Source: https://virtualdj.com/articles/how-to-balance-dj-levels

### B5. Limiter behaviour
- FACT (Serato DJ Pro): Past the red, the limiter stops the output from rising while the meter keeps showing how far over the threshold you are. "Lit red segments indicate that the limiter is actively affecting your audio, which can degrade the quality of your sound. Keeping the level out of the red is recommended at all times." Source: search snippet of https://support.serato.com/hc/en-us/articles/224966287 (page returned 403 to WebFetch)
- FACT (Traktor): Keep the limiter on in internal mode. Overdriving with it on "will slightly lose dynamic range". With it off, "the sound will distort noticeably." PRO 3 has Classic (allows slight digital distortion) and Transparent limiter types, and the LIMITER display turns yellow when active. Source: https://support.native-instruments.com/support/solutions/articles/69000879489-digital-djing-and-sound-quality-handling-levels-in-traktor
- FACT (djay): Keep the limiter on as a safety net, "designed to prevent harsh distortion when the signal exceeds 0 dBFS." Source: https://help.algoriddim.com/topic/using-djay/understanding-headroom-gain-and-the-limiter-in-djay
- DON'T: Drive loudness with the limiter. "A limiter should not be the engine driving your loudness." Constant limiting flattens drums. Source: https://virtualdj.com/articles/what-causes-dj-clipping
- **[uncertain]** Pushing the master into a limiter: DJTT (2008) says it is acceptable "as long as you have a limiter or compressor on" but warns that hard clipping causes "pumping and breathing" (https://djtechtools.com/2008/08/29/dont-crash-the-plane-follow-these-rules). Digital DJ Tips says software limiting "has a detrimental effect on sound quality" (https://www.digitaldjtips.com/a-practical-guide-to-volume-settings-for-djs/). The consensus across vendors is to keep it on as a safety net but not to rely on it.
- Rekordbox: I found no official documentation of its master limiter. Not covered.

### B6. Loudness creep through the night
- FACT: "The human ear gets 'used' to any given volume level", which pushes DJs to keep turning up. Where the PA is set "artificially low" to protect it, DJs push into the red, "a vicious circle." Source: https://www.digitaldjtips.com/untitled/
- FACT: A master reading of +2 dB that sounds loud at soundcheck can seem quiet by the end of the night. Set the level at soundcheck, don't exceed it, and have someone else monitor the floor. Source: https://djtechtools.com/2015/01/25/what-you-need-to-know-about-protect-your-hearing
- DO: Pick a level early and "resist the urge to continue to increase it." Your "ears are just getting used to the level." Source: https://serato.com/latest/blog/18499/djlife-ear-protection
- FACT: "Over the course of a set, your ears will fatigue greatly and loudness perception decreases dramatically." Source: https://djtechtools.com/2008/08/29/dont-crash-the-plane-follow-these-rules
- DON'T: Raise gain whenever a track feels dull. It produces a set that "gets louder and more distorted over time." Source: https://virtualdj.com/articles/how-to-balance-dj-levels
- FACT: Some venues use slow auto-levelers (for example the RC Audio Leveliza) that adjust the average level over minutes to manage DJ "gain creep" (opinion/trade piece). Source: https://midnightrebels.com/why-redlining-dj-mixer-destroys-club-sound-system-dynamics/

### B7. Ear protection / playing too loud
- FACT: "Any sustained high volume (above 85dB) over time is likely to damage your hearing." Source: https://www.digitaldjtips.com/7-ways-djs-can-protect-their-hearing/
- DO: Turn booth monitors down or off between transitions. Use musician's earplugs (foam plugs "are no good for DJs") and over-ear headphones that block outside noise. Take rest days between gigs. Ringing the next day means your precautions weren't enough. Avoid playing in the red, since distortion may harm hearing even at moderate levels. Source: https://www.digitaldjtips.com/7-ways-djs-can-protect-their-hearing/
- DO: Put earplugs in on entering the club (that removes 30 to 60 minutes of extra exposure). Take 2 to 3 minute breaks between mixes. Hearing is most sensitive at 3 to 4 kHz. "Continuous noise for 1-3 hours straight" is the main risk. Source: https://djtechtools.com/2015/01/25/what-you-need-to-know-about-protect-your-hearing
- DO: Keep monitors "at a responsible level" and take breaks. Source: https://serato.com/latest/blog/18499/djlife-ear-protection
- DO: Keep headphone level low enough to cue for a whole set without fatigue. Source: https://virtualdj.com/articles/how-to-balance-dj-levels
- **[uncertain]** Earplug attenuation numbers (12 to 24 dB; "at least 17 dB, over 23 dB over-isolates") came only from earplug-retailer review sites in search snippets and were not verified. No fetched source gives an official dB SPL / time exposure table. NIOSH/OSHA weren't consulted.

## 7. Set building and energy flow

### 1. Warm-up vs peak time vs closing slots
#### Warm-up / opening DJ
- **DO:** Treat the warm-up job as getting people "tapping, nodding, and swaying", not dancing hard. "Your job as an opening DJ isn't to get people dancing like crazy." Source: https://www.digitaldjtips.com/how-to-warm-up-for-big-name-djs/
- **DO:** For a 2-hour opener, start at about 120 BPM and hold it for the first 30 minutes. Then rise gradually to about 125-126 BPM by the end, when the headliner plays 126-128 BPM at peak. Source: https://www.digitaldjtips.com/how-to-warm-up-for-big-name-djs/
- **DO:** Keep a warm-up inside a narrow 4-8 BPM window. Example ranges are house 118-124, techno 124-128 and deep dance 117-121. Finish just below the BPM the headliner usually opens at. Source: https://blog.dubspot.com/tips-for-opening-djs-josh-wink-hector-romero-mike-huckaby-dj-dan-shiftee
- **DO:** Build a 90-minute opener in three 30-minute phases. Phase 1 sets tone, not energy, while the room is still filling. Phase 2 nudges energy up in small steps. Phase 3 lands "at an energy level just *below* where the headliner will pick it up." Source: https://blog.dubspot.com/tips-for-opening-djs-josh-wink-hector-romero-mike-huckaby-dj-dan-shiftee
- **TIP:** Dubspot tracks kick loudness across the opener: about -10 dB early, -7 dB in the middle, -5 dB in the final stretch. Roll off the bass early, use longer transitions and leave space. [uncertain: only one source gives these numbers] Source: https://blog.dubspot.com/tips-for-opening-djs-josh-wink-hector-romero-mike-huckaby-dj-dan-shiftee
- **DON'T:** Play peak-time bombs early. "You don't start out playing peak-time bombs from Steve Angello or Tiesto early on." Start with warm, percussive, rhythmic tracks. Source: https://www.digitaldjtips.com/how-to-warm-up-for-big-name-djs/
- **DO:** Play familiar music in the warm-up, but not peak-time tracks. Use lower-energy, lower-tempo tunes with a familiar feel, such as older tunes. Source: https://www.digitaldjtips.com/5-essential-tips-for-playing-a-great-warm-up-set/
- **DON'T:** Play the headliner's tracks. Bury them in your library before the gig. Source: https://www.digitaldjtips.com/how-to-warm-up-for-big-name-djs/
- **DON'T:** Play productions by anyone on the lineup unless you have asked them first (DJ Shy One, quoted by Red Bull). Avoid leaving a big BPM jump for the next artist. DJ Anna Wall recommends researching the headliner's vibe. *(search snippet only; the page would not load)* Source: https://www.redbull.com/us-en/how-to-play-warm-up-dj-sets-guide
- **DON'T:** Force the peak too early. A good warm-up "isn't about trying to steal the show", it is about "giving the headliner somewhere to go." Save your biggest records for later sets (AJ Christou). Source: https://www.unvrs.com/updates/the-art-of-the-warm-up-aj-christou-interview
- **DON'T:** Play your favourite peak-time track in an opening slot: "Save your favorite peak-time track for the closing slot, not the opening one." Source: https://blog.dubspot.com/tips-for-opening-djs-josh-wink-hector-romero-mike-huckaby-dj-dan-shiftee
- **DO:** Remember "You are *not* the whole night." Keep the biggest tracks back so the DJs after you have room to go somewhere. Source: https://www.digitaldjtips.com/5-essential-tips-for-playing-a-great-warm-up-set/
- **DO:** Hand over cleanly. About 25 minutes before the headliner, drop a known singalong track to push the floor to about full. Follow it with two rhythmic tracks that keep energy up without going wild, which leaves roughly 10-15 minutes. Ask the headliner what they want to be left with ("something slower / faster / more techy"). Source: https://www.digitaldjtips.com/how-to-warm-up-for-big-name-djs/
- **TIP:** A dancefloor that is three-quarters full means the headliner is not far away. Source: https://www.digitaldjtips.com/how-to-warm-up-for-big-name-djs/
- **DO:** Arrive at least 30 minutes early, end exactly on time and stay to the end. Source: https://blog.dubspot.com/tips-for-opening-djs-josh-wink-hector-romero-mike-huckaby-dj-dan-shiftee

#### Peak time
- **DO:** Use the higher Mixed In Key energy levels at peak time. Levels 8-10 are "high intensity, often big club or festival moments" and 6-7 are "danceable and upbeat, suited to many club settings". Use low-to-medium levels for a warm-up. Source: https://mixedinkey.com/workflows/use-energy-level-detection/
- **TIP:** One forum DJ's 6-hour plan: opening at 120-126 BPM (deep/funky house, 1.5-2 h), main section at 126-128 (tech house), peak at 128-134 (nothing above 134), then a close easing from 134 back to 126. This is one poster's plan, not a consensus. Source: https://forum.djtechtools.com/t/6hr-set-need-advice/34481

#### Closing / end of night
- **DO:** Close with slower tunes "to cap off the night and send everyone home smiling." Source: https://www.digitaldjtips.com/how-to-survive-an-8-hour-dj-set/
- **TIP:** If you have played 128 BPM house all night, a 118 BPM final tune may be "just the ticket." The reverse works if the night has been too laid-back. Send people home singing something great. Replaying an earlier big track at the end is an option. *(search snippet only)* Source: https://digitaldjtips.com/?p=12132 (Digital DJ Tips, "7 Secrets For Picking A Killer Last Track")
- **DO:** Check the venue's closing time and lights-up cue in advance, because the music is often cut before a proper last track. *(search snippet only)* Source: https://promobile.org.uk/issues/articles/183/Slowing-It-Down
- [uncertain] **Closing energy:** Digital DJ Tips (8-hour set) recommends winding down with slower tracks. Ferry Corsten builds his sets toward "a big euphoric ending" (https://www.digitaldjtips.com/how-to-choose-tracks-ferry-corsten/). Dubspot calls the closing slot the place for your favourite peak-time track. The difference depends on context: a festival or headline set usually ends on a climax, while the last DJ of an all-night club set usually winds down.

### 2. Energy curve across a set
- **DO:** Change energy by **one Mixed In Key level at a time** when you can. Staying at the same level holds the groove, one step up lifts the room and one step down calms it. Source: https://mixedinkey.com/workflows/use-energy-level-detection/
- **DON'T:** Jump from energy 9-10 straight down to about 5 unless you mean to. The floor "can lose momentum." Source: https://mixedinkey.com/workflows/use-energy-level-detection/
- **TIP:** MIK energy bands: 1-2 very chill/atmospheric; 3-5 low to medium, lounge or smooth groove; 6-7 danceable and upbeat; 8-10 high intensity. Energy is separate from BPM, so a 120 BPM track can rate low. Bright high frequencies push the score up. Treat the score as a guide and let your ears and the crowd overrule it. Source: https://mixedinkey.com/workflows/use-energy-level-detection/
- **DO:** Shape the set as peaks and valleys. "At the peaks, you're telling your audience when to get excited; at the valleys, you're giving them a chance to breathe." Source: https://mixedinkey.com/book/control-the-energy-level-of-your-dj-sets/
- **DON'T** (transition energy rules, all from the same source):
  - Mix from a high-intensity section straight into an intro.
  - Go from one breakdown into another breakdown.
  - Go from a breakdown into another track's high-intensity section.
  - Mix anything new over a breakdown. Let it play through, then bring in the next track's normal or high section.
  Source: https://mixedinkey.com/book/control-the-energy-level-of-your-dj-sets/
- **TIP:** A typical dance track runs intro > normal > high > breakdown > high > outro. Dance music is phrased in 32-beat blocks, so start new tracks on phrase boundaries. Mix out of a chorus so the crowd hears the most familiar part first. Source: https://mixedinkey.com/book/control-the-energy-level-of-your-dj-sets/
- **DO:** Give breathers in a long set: "If you want to keep the floor pumping all night, you've got to give your audience a chance to catch their breath." Source: https://www.digitaldjtips.com/how-to-survive-an-8-hour-dj-set/
- **DO:** Structure a set as four acts. Act 1 is linear and steady. Act 2 adds floor fillers and tempo. Act 3 builds to a peak using "triads" of three songs matched in genre, tempo and intensity. Act 4 holds the peak and then winds down. Source: https://djtechtools.com/2018/01/08/reading-dance-floor-important-dj-skill/
- **DON'T:** Blow your best tracks in the first hour of a multi-hour set. Plan blocks a few songs ahead. Source: https://wearecrossfader.co.uk/blog/how-to-read-a-crowd-as-a-dj/
- **DO:** Space out vocal tracks, with a few instrumentals between each, so every vocal stands out and the crowd can breathe (Ferry Corsten, trance). Source: https://www.digitaldjtips.com/how-to-choose-tracks-ferry-corsten/
- **TIP:** Long, repetitive blends make hours feel short, and quick build-and-drop tracks create bursts. Keep a long track or edit ready for toilet breaks or for preparing a big mix. Source: https://www.digitaldjtips.com/how-to-survive-an-8-hour-dj-set/
- **TIP:** In a long night, a big tune can be played two or three times "as long as the spins are spaced out enough", because the crowd turns over. Source: https://www.digitaldjtips.com/how-to-survive-an-8-hour-dj-set/
- **DO (fatigue):** If dancers leave after a long high-energy stretch, usually in act 2 or 3, they are burned out. Drop the intensity, give a break, then rebuild more slowly than the first time. Source: https://djtechtools.com/2018/01/08/reading-dance-floor-important-dj-skill/
- **DO:** Add musical variety before sustained fast tempo drives people off the floor from exhaustion, not after. Source: https://www.thomannmusic.com/blog/learn/reading-the-audience-as-a-dj-understand-the-crowd/
- [uncertain] **Gradual BPM ramps:** A vendor guide (mixgraph.io) suggests about +1 BPM per transition, for example 122 to 130 over 10 tracks, and holding BPM steady inside energy blocks. It also says to peak just before the end of a set, not at the end. Only a search snippet was seen, from a software vendor, and no DJ source confirms it. *(search snippet only)* Source: https://www.mixgraph.io/learn/dj-set-planning-guide

#### How long tracks play / tracks per hour
- [uncertain] **No fixed rule. Sources range widely:**
  - **Techno/minimal:** "I don't mind 1 or 2 minutes a track" (deevey). Source: https://forum.djtechtools.com/t/at-a-club-how-much-of-a-song-do-you-typically-play/21548
  - **Trance/progressive:** about 5-6 min tracks with long build-ups, so let most play out; cutting them short ruins them (guiltyblade). One progressive DJ plays close to 8 min per song (gbushkuhl). Source: https://forum.djtechtools.com/t/length-of-each-song-for-a-set/28560
  - **Ferry Corsten (trance):** a 1-hour set is typically 13-14 tracks, about 4-4.5 min each. He chose 19 tracks for a 60-90 min brief. Source: https://www.digitaldjtips.com/how-to-choose-tracks-ferry-corsten/
  - **Top 40 / electro / dirty Dutch:** anywhere from "30 seconds to essentially the entire song", because these tracks have few good mix points (Frank112916). Other posters average 2 min, 2-3 min, or 4-5 min. Source: https://forum.djtechtools.com/t/length-of-each-song-for-a-set/28560
  - **Genre-neutral club play:** about 4-5 songs per 20 minutes (tekki). Source: https://forum.djtechtools.com/t/at-a-club-how-much-of-a-song-do-you-typically-play/21548
  - **Festival "1-2 minutes per track":** NOT confirmed by any source I fetched. Crossfadr only says big festival sets are "an hour's worth of familiar tracks, ones that remain recognizable even with mixing." Source: https://crossfadr.com/?p=1716
- **DO:** Let a track run longer when the floor is enjoying it, and mix out after the first verse if the reaction is lukewarm (DJ_Nada). Source: https://forum.djtechtools.com/t/at-a-club-how-much-of-a-song-do-you-typically-play/21548 . DJ TechTools makes the same point: don't "mix really fast to the next track if people are enjoying it." Source: https://djtechtools.com/2018/01/08/reading-dance-floor-important-dj-skill/
- **TIP:** Vary transition lengths. All-short sounds like shuffle, and all-long sounds like a jukebox (wrong_chris). Source: https://forum.djtechtools.com/t/length-of-each-song-for-a-set/28560

### 3. Reading the crowd
#### Signs
- **Positive:** arms and hands in the air, whole-body movement, and the most connected dancers with their eyes closed. Keep the direction and let tracks play out. Source: https://djtechtools.com/2018/01/08/reading-dance-floor-important-dj-skill/
- **Positive:** smiles, energetic dancing, clapping, raised hands and loud singalongs. People at the bar moving to the beat means the crowd is ready. Source: https://www.thomannmusic.com/blog/learn/reading-the-audience-as-a-dj-understand-the-crowd/
- **Positive (early in the night):** nodding heads, tapping feet and people drifting toward the floor mean you are on the right track. Source: https://www.digitaldjtips.com/how-to-read-a-crowd-and-what-happens-if-you-dont/
- **Boredom:** "arms crossed, hips stopped, people talking too much instead of dancing", or a "thousand-yard stare." Source: https://djtechtools.com/2018/01/08/reading-dance-floor-important-dj-skill/
- **Flat room:** "bored faces and fixed stares at mobile phones", or people dancing without emotion. Source: https://www.thomannmusic.com/blog/learn/reading-the-audience-as-a-dj-understand-the-crowd/
- **Staring at the booth instead of dancing:** check five things in order. Are songs being cut short? Are there abrupt genre or BPM jumps? Is the beatmatching sloppy? Are FX overused? Does the music match the night's vibe? Source: https://djtechtools.com/2018/01/08/reading-dance-floor-important-dj-skill/
- **DON'T:** Overreact to movement. People drift between rooms and the bar and come back. Source: https://wearecrossfader.co.uk/blog/how-to-read-a-crowd-as-a-dj/ and https://www.thomannmusic.com/blog/learn/reading-the-audience-as-a-dj-understand-the-crowd/
- **DON'T:** React to an isolated negative gesture. Act only when it comes with falling energy or people leaving. Source: https://www.thomannmusic.com/blog/learn/reading-the-audience-as-a-dj-understand-the-crowd/
- **TIP:** Repeated requests for the same kind of music mean your taste and the room's have diverged, so adapt the strategy. A single request means little. Sources: https://www.thomannmusic.com/blog/learn/reading-the-audience-as-a-dj-understand-the-crowd/ and https://wearecrossfader.co.uk/blog/how-to-read-a-crowd-as-a-dj/

#### Responses
- **DO:** If the floor keeps fading, "Mix out as soon as you can into a safe floor filler." If two or more tracks in a row miss, "forget about the rules" and play a safe floor filler. Source: https://djtechtools.com/2018/01/08/reading-dance-floor-important-dj-skill/
- **DO:** React with a different track before a mass exodus starts. Thomann gives the example of 80% of guests leaving the floor as a herd-driven exodus. Source: https://www.thomannmusic.com/blog/learn/reading-the-audience-as-a-dj-understand-the-crowd/
- **DO:** When the room wears thin, play a "wild card tune they wouldn't expect. Not a total opposite genre, maybe a throwback or a cool edit" (Jamie Hartley). Source: https://wearecrossfader.co.uk/blog/how-to-read-a-crowd-as-a-dj/
- **DO:** Treat tempo changes as experiments and judge them over "a handful of tracks", not one. Source: https://wearecrossfader.co.uk/blog/how-to-read-a-crowd-as-a-dj/
- **DO:** Find the livelier early arrivals, notice what moves them and give them more of it. "These first dancers often hook others onto the dance floor." Source: https://djtechtools.com/2018/01/08/reading-dance-floor-important-dj-skill/
- **DON'T:** Make drastic style changes. Keep transitions subtle, because a drastic shift can empty the floor. Source: https://www.thomannmusic.com/blog/learn/reading-the-audience-as-a-dj-understand-the-crowd/
- **DON'T:** Fire hits in rapid succession while people are still struggling to get to the floor from a busy bar. Source: https://www.thomannmusic.com/blog/learn/reading-the-audience-as-a-dj-understand-the-crowd/
- **DON'T:** Cut classics short before their iconic solo or bridge, especially with older crowds. Source: https://www.thomannmusic.com/blog/learn/reading-the-audience-as-a-dj-understand-the-crowd/
- **DO:** Respect the brief early in a set: "If the brief is commercial, you can't open with obscure leftfield records and expect patience." Source: https://wearecrossfader.co.uk/blog/how-to-read-a-crowd-as-a-dj/
- [uncertain] **How to react to an emptying floor:**
  - Digital DJ Tips, writing about warm-up sets, says "Don't panic. This is actually a great thing." Dancers need breaks, and an empty floor tells you what the crowd doesn't like (https://www.digitaldjtips.com/how-to-read-a-crowd-and-what-happens-if-you-dont/ and https://www.digitaldjtips.com/how-to-warm-up-for-big-name-djs/).
  - DJ TechTools and Thomann say to react fast with a safe floor filler.
  - Likely reconciliation: in a warm-up, an empty floor is normal and worth learning from. In prime time it calls for fast correction.

#### Familiar tracks and requests
- **DO:** Lean on proven tracks, "the hard-working tunes that always seem to work", and cap the number of risky tunes you pack. Source: https://www.digitaldjtips.com/rock-the-dancefloor/how-to-pack-the-perfect-dj-set/
- **TIP:** Pair a classic with a new release to give the crowd a sense of recognition (Ferry Corsten). Source: https://www.digitaldjtips.com/how-to-choose-tracks-ferry-corsten/
- **DON'T:** Play requests blindly. "Someone will always ask for Beyoncé, but that doesn't mean you have to play it." If requests cluster around one style, take it as a clue. Source: https://www.digitaldjtips.com/how-to-read-a-crowd-and-what-happens-if-you-dont/
- **DO:**
  - Weave requests in where they fit the flow, and never abandon a planned transition because a request arrived.
  - Favour requests from people who are dancing over obscure asks from the edges of the room.
  - "They're requests, not demands."
  - Club DJs generally don't take requests, while mobile/wedding DJs are expected to.
  - If you must play a request that could empty the floor, name-check the requester on the mic.
  Source: https://www.digitaldjtips.com/how-to-handle-requests-when-djing/

### 4. Tempo and genre progression across a night
- **DO:** Split a long night into opening, primetime and after-hours segments, each with its own playlist, and edit them live. One 9pm-5am example: R&B and hip-hop classics, then uptempo pop and chart around midnight, then house and indie dance, then slower tracks to close. Source: https://www.digitaldjtips.com/how-to-survive-an-8-hour-dj-set/
- **DO:** Raise warm-up tempo from about 120 to 125-126 BPM over two hours, when the following DJ peaks at 126-128. Source: https://www.digitaldjtips.com/how-to-warm-up-for-big-name-djs/
- **DON'T:** Jump genres hard. Deep house listeners will likely not appreciate a move from electro into trance. A safer arc is deep house, then tech house, then techno (Nicky_H, 3heads). Source: https://forum.djtechtools.com/t/6hr-set-need-advice/34481
- **TIP:** A 5-hour set held at about 124 BPM the whole way, using only deep and tech house, worked for one DJ (Dubstyles1). Source: https://forum.djtechtools.com/t/6hr-set-need-advice/34481
- [uncertain] **BPM vs perceived energy:** a laid-back set can run at 130 BPM and an energetic one at 126. "It's all in the tracks, not in the stats" (Michielygil). Mixed In Key also treats energy as independent of BPM. So a BPM ramp is a weak proxy for energy, and an AI should track energy and BPM separately. Sources: https://forum.djtechtools.com/t/6hr-set-need-advice/34481 and https://mixedinkey.com/workflows/use-energy-level-detection/

### 5. Set length and planning vs improvising
- [uncertain] **Set length:**
  - Hifi Sean: "2 hours is always a great set length."
  - Terry Farley prefers 3 hours ("my ears are mush by 4").
  - Simon Dunmore (Defected): "An hour is not enough time to be creative nor gives any margin to introduce, let alone break new music."
  - Fabric's Andy Blackett: all-night one- or two-DJ shows sell fastest.
  - Jeff Mills' 1h45 closing set was the only one over 90 minutes at Feel My Bicep, which shows 60-90 minutes is common at events.
  - Source: https://909originals.com/2019/12/04/time-for-a-new-industry-standard-why-one-hour-dj-sets-just-dont-cut-it/
  - Other figures: Digital DJ Tips' example warm-up is 2 hours and Dubspot's is 90 minutes. A non-authoritative blog claims openers play 1-1.5 h, headliners 2-3 h and festival sets 45-75 min *(search snippet only, djwillgill.com, low credibility)*.
- **DO:** Plan tracks, not a full set. Prepare 3-4 opening songs, some mid-tempo bobbing tracks, a few peak-time singalongs and a few possible closers. Don't script the whole set. Source: https://www.digitaldjtips.com/how-to-warm-up-for-big-name-djs/
- **DO:** Pack about 2x what you will play. A 3-hour gig at about 3 minutes per song is about 60 songs played, so pack about 120. Play from that crate rather than your master library. Source: https://www.digitaldjtips.com/rock-the-dancefloor/how-to-pack-the-perfect-dj-set/
- **DO:** Group crate tracks into clusters of 2-4 that suit each other. Put the crate in rough order with warm-up tracks at the top. Expect to deviate: "No DJ ever sticks to his or her set-list." Source: https://www.digitaldjtips.com/rock-the-dancefloor/how-to-pack-the-perfect-dj-set/
- **DO:** Use the software's temporary "prepare" crate to hold candidate tracks and build short runs of 3-5 songs that work together. *(search snippet only)* Source: https://www.digitaldjtips.com/how-using-the-prepare-crate-makes-your-dj-sets-better/
- **DO:** Rehearse "triads", sets of three songs matched in genre, tempo and intensity, as building blocks. Source: https://djtechtools.com/2018/01/08/reading-dance-floor-important-dj-skill/
- **DO:** Know your track count for the slot so "your set ends on your terms", and leave room for the climax (Ferry Corsten). Source: https://www.digitaldjtips.com/how-to-choose-tracks-ferry-corsten/
- **DON'T:** Over-plan a warm-up. You "simply cannot 'plan' a warm-up." Keep mini-sets in mind and adapt to how fast the room fills. Source: https://www.digitaldjtips.com/5-essential-tips-for-playing-a-great-warm-up-set/
- **DO:** Arrive early and watch the room before you play, to learn "when it's time to give them a change of style or rest." Source: https://www.digitaldjtips.com/how-to-read-a-crowd-and-what-happens-if-you-dont/
- **DON'T:** Start a set's real energy before the venue is about a third to half full, or you fill the bar instead of the floor. Source: https://www.thomannmusic.com/blog/learn/reading-the-audience-as-a-dj-understand-the-crowd/

## 8. Cue points, hot cues, loops and track prep

### B1. Beat grid first
- DO: Verify the beat grid before setting any cue or loop. Quantize snaps cues and loops to the grid, not to the audio: "Quantize does not relate to the audio just the beat grid!" Sources: https://londonsoundacademy.com/blog/rekordbox-beat-grid-tips , https://digitaldjpool.com/blog/hot-cues-for-djs/
- DO: Check the grid through the whole track, not just the start. Source: https://londonsoundacademy.com/blog/rekordbox-beat-grid-tips
- TIP: Auto-gridding is "spot on 95% of the time" for house, techno and electro. Hip-hop, drum and bass and dubstep (swung or off-beat), and vocal-heavy tracks, need more manual work. Source: https://londonsoundacademy.com/blog/rekordbox-beat-grid-tips
- TIP: Fix half or double tempo misreads with the x2 and /2 controls (for example 174 read as 87), and keep the whole library in one tempo range so BPM sorting works. Source: https://londonsoundacademy.com/blog/rekordbox-beat-grid-tips
- TIP: For an ungriddable track (live band or vinyl rip), align the grid to a 4- or 8-bar section that holds tempo and save it as a looped cue. Source: https://londonsoundacademy.com/blog/rekordbox-beat-grid-tips
- TIP: Mixed In Key's rekordbox workflow is to analyze only BPM and Grid in rekordbox first, so imported cues align with the grid, then inspect cue positions against the grid on a small test batch. Source: https://mixedinkey.com/?p=29235
- TIP: Some DJs keep hot cue slot 1 as the grid marker and start assigning cues at slot 2, so the grid is never disturbed (users Remote and DvlsAdvct, Traktor). Source: https://forum.djtechtools.com/t/how-do-you-arrange-your-cues/8363

### B2. Where pros set cues
- DO: Snap every structural cue to the first downbeat of a phrase, not to an interesting sound. Phrases usually run 8-16 bars. Source: https://digitaldjpool.com/blog/hot-cues-for-djs/
- DO: Use a six-cue template: A first clean downbeat, B main mix-in phrase, C first vocal or hook, D main drop or chorus, E breakdown or second section, F start of the mix-out phrase. On a short pop track A and B may coincide. On a long club mix they may sit 16 or 32 bars apart. Source: https://digitaldjpool.com/blog/hot-cues-for-djs/
- DO: If a vocal starts before beat 1 (a pickup), keep the main cue on the downbeat and put the pickup on a spare pad. Source: https://digitaldjpool.com/blog/hot-cues-for-djs/
- TIP: We Are Crossfader's chronological top-row layout: 1 Start/Intro, 2 Build-up ("often 8 to 16 bars before" the drop), 3 Drop, 4 Breakdown or second break (often used to mix out). The bottom row holds performance cues such as vocal chops, hits and loops (example: a 4-beat loop). Source: https://wearecrossfader.co.uk/blog/hot-cues-complete-guide/
- TIP: At minimum, set cues on the first beat and on a key section (chorus, drop or breakdown). Source: https://www.digitaldjtips.com/rekordbox-dj-tips-tricks-hot-cue-tips-for-beginners/
- DON'T: Fill all 8 pads by default. "Some may only need two or three hot cues." Start with 4-6 and leave spares. Sources: https://wearecrossfader.co.uk/blog/hot-cues-complete-guide/ , https://digitaldjpool.com/blog/hot-cues-for-djs/
- TIP: Pre-set cues 16 or 32 bars before the drop or breakdown as launch points, and press play when the outgoing track reaches a phrase start (user TCMuc, Traktor). Source: https://forum.djtechtools.com/t/question-about-mixing-on-the-fly/41838
- TIP: For a beatless intro, put the cue on the first beat where the drums enter, beatmatch from there, then beat-jump back into the intro in grid increments (4, 8 or 16 beats). This depends on an accurate grid. Source: https://www.digitaldjtips.com/?p=2752659
- TIP: Name cues with bar counts as memory aids, for example "Intro 64, Beats 64, Bass 32, Main, Vox, Mix Out 64" (user lethal_pizzle). Source: https://forum.djtechtools.com/t/how-do-you-arrange-your-cues/8363

### B3. Hot cues vs memory cues
- DO: Use hot cues for positions you trigger instantly during playback, and memory cues for navigation, countdowns and warnings. In rekordbox, a memory cue jumps and pauses, while a hot cue starts playback. Sources: https://digitaldjpool.com/blog/hot-cues-for-djs/ , https://wearecrossfader.co.uk/blog/hot-cues-complete-guide/
- TIP: Example warning cue: a memory cue 32 bars before the outro, with a hot cue on the outro downbeat. Source: https://digitaldjpool.com/blog/hot-cues-for-djs/
- TIP: The djcues tool (third-party, rekordbox) places memory cues a default 16 bars before their corresponding hot cues as countdowns. Source: https://pypi.org/project/djcues/
- TIP: Using memory cues for navigation frees hot cues for performance. Memory cues can store loops that auto-activate when reached. Source: https://wearecrossfader.co.uk/blog/hot-cues-complete-guide/
- **[uncertain] Cue slot limits.** digitaldjpool says rekordbox stores "up to 16 Hot Cues and 10 memory cues", Serato 8, Traktor 8, VirtualDJ 8 by default (https://digitaldjpool.com/blog/hot-cues-for-djs/). We Are Crossfader says "up to 8" hot cues (https://wearecrossfader.co.uk/blog/hot-cues-complete-guide/). Neither was checked against official manuals. Treat 8 hot cues as the portable lowest common denominator.

### B4. Color-coding conventions (no universal standard)
- TIP: One function-based scheme, applied across the whole library: Green = safe start or first downbeat, Blue = mix zone (in or out), Yellow = vocal begins, Red = drop or chorus, Purple = breakdown, Orange = warning or special. Source: https://digitaldjpool.com/blog/hot-cues-for-djs/
- TIP: djcues defaults: A First Beat green, B Loop In green, C Vocal or Build-up yellow, D Drop red, E Breakdown blue, F Special purple, G Outro cyan, H Loop Out orange. Source: https://pypi.org/project/djcues/
- TIP: Another DJ's scheme: green = starting kick, red = start of the build to the drop or chorus, yellow = drop or chorus, blue = breaks or misc. Source (search snippet): https://blog.zzounds.com/2019/01/10/setting-hot-cue-points/
- TIP: Software defaults: rekordbox's CDJ scheme makes new hot cues green and saved loops orange, with 16 selectable colors. Serato's first cue is always red, with 18 colors. Traktor hot cues can't be recolored (blue cue, green loop, white grid, yellow load, orange fade). Source: https://wearecrossfader.co.uk/blog/hot-cues-complete-guide/
- **[uncertain] Color meaning.** Sources conflict. Blue means mix zone (digitaldjpool), breakdown (djcues), breaks (zzounds) or drop (We Are Crossfader's example of Pink intro, Blue drop, Green outro). Red means drop (digitaldjpool, djcues) or build start (zzounds). Only "consistent within your own library" is agreed. Engine implication: define your own fixed function-to-color map.

### B5. Loops and beat jump
- DO: Loop an instrumental intro or outro section to extend the mixable window when it's too short. You can also loop an outro to create an intro. Sources: https://wearecrossfader.co.uk/blog/dj-looping-guide/ ; search snippet: https://violetrecording.com/how-to-use-loops-when-djing/
- DO: Keep Quantize on so loop in and out points snap to the grid. Otherwise loops "can fall off-grid". Sources: https://wearecrossfader.co.uk/blog/dj-looping-guide/ ; Serato (search snippet): https://support.serato.com/hc/en-us/articles/360000067736
- TIP: Common loop lengths are 1, 2, 4 and 8 beats or more. Traktor's preset auto-loops are 4, 8 and 16 beats. A 1-beat loop works for build-ups but is "not generally the best bet for transitions". Source: https://wearecrossfader.co.uk/blog/dj-looping-guide/
- TIP: djay's auto-loop offers 1 to 32 beats (search snippet: https://help.algoriddim.com/user-manual/djay-ios/dj-tools/cueing-looping/loops). djcues uses a 4-bar default for Loop In and Loop Out (https://pypi.org/project/djcues/).
- **[uncertain] Serato auto-loop range.** Serato's support page is described in search results as "1/32 to 32 bars", while Serato DJ Lite is "1 bar to 8 bars" (https://support.serato.com/hc/en-us/articles/226382007-Auto-Looping). The page returned 403, so the unit (beats or bars) couldn't be confirmed.
- TIP: Shrink a loop progressively during a breakdown to build tension before a drop. Source: https://wearecrossfader.co.uk/blog/dj-looping-guide/
- DON'T: Hold a loop too long, because it kills momentum. Exit it so it doesn't clash with the incoming phrasing. Source: https://wearecrossfader.co.uk/blog/dj-looping-guide/
- TIP: A loop roll is momentary. The playhead keeps running underneath, so releasing it returns to where the track would have been. Source: https://wearecrossfader.co.uk/blog/dj-looping-guide/
- TIP: Beat jump moves in grid increments (for example 4, 8 or 16 beats) while staying in sync. Common uses are jumping back 16 bars from a drop to find a mix-in point (user deevey, https://forum.djtechtools.com/t/question-about-mixing-on-the-fly/41838) and mixing beatless intros backwards (https://www.digitaldjtips.com/?p=2752659).
- TIP: Apply FX only at the end of a phrase, ideally at the end of a bar. Source: https://wearecrossfader.co.uk/blog/hot-cues-complete-guide/

### B6. Automated structure and cue analysis
- TIP: Rekordbox phrase analysis labels sections and shows them along the bottom of the overall waveform. Phrases are editable. Electronic mode uses Intro / Up / Down / Chorus / Outro, and a pop mode uses Intro / Verse / Chorus / Bridge. The genre mode is chosen automatically and can be overridden. Sources (search snippets): https://rekordbox.com/en/feature/djing/ , https://community.algoriddim.com/t/better-waveforms/17071 ; labels confirmed at https://pypi.org/project/djcues/
- **[uncertain] Phrase-analysis accuracy.** A VirtualDJ forum user (DJ VinylTouch) calls phrase detection "highly error-prone", says it mostly guesses from frequency activity, usually needs manual correction and is mainly useful for DMX lighting. User groovindj notes odd labels such as "Up" appearing several times in a row (https://virtualdj.com/forums/257055/Wishes_and_new_features/Phrase_Analysis.html). An Algoriddim user calls it "not always accurate/helpful" (search snippet). A Loop.fans review calls it a useful map for beginners but "rigid" (search snippet). Engine implication: treat auto phrase labels as hints and validate them against the beat grid and energy.
- TIP: The djcues heuristic places the Drop on "the first Chorus after 20% of the track" and the Vocal cue on the first strong vocal onset. All positions snap to the grid. Source: https://pypi.org/project/djcues/
- TIP: Mixed In Key auto-sets up to 8 cue points (for Serato and Traktor, and rekordbox via XML). They cover intros, breakdowns, drops and mix-outs, and a reviewer found them "usually right on phrase". The same reviewer says "Mixed In Key can't always accurately guess where you want the other cues to be". Sources: https://www.digitaldjtips.com/mixed-key-7-brings-auto-cue-points-serato-traktor/ , https://mixedinkey.com/?p=29235
- **[uncertain] Mixed In Key energy scale.** The 2015 Digital DJ Tips review describes Low / Medium / High energy levels (https://www.digitaldjtips.com/mixed-key-7-brings-auto-cue-points-serato-traktor/). Current Mixed In Key and Serato pages describe a 1-10 scale (search snippet: https://serato.com/dj/expand-your-setup/mixedinkey). The scale probably changed between versions.

### B7. Prep workflow
- DO: Follow this order: import, auto-analyze, check and fix the grid, then set cues and loops. Save a cue at the track start to mark that the grid has been checked. Sources: https://londonsoundacademy.com/blog/rekordbox-beat-grid-tips , https://digitaldjpool.com/blog/hot-cues-for-djs/
- DO: Grid and cue new tracks as you acquire them, not the night before a gig. Source: https://londonsoundacademy.com/blog/rekordbox-beat-grid-tips
- TIP: Keep per-track notes on BPM switches, vocal stabs, percussion changes and breakdowns in the comments field (user Janky). Source: https://forum.djtechtools.com/t/question-about-mixing-on-the-fly/41838
- TIP: Before overwriting cues with an auto-cue tool, back up the collection. "Do not overwrite performance cues you want to keep." Source: https://mixedinkey.com/?p=29235
- TIP: In rekordbox, to get a second independent cue set for one track, change the case of one letter in its filename and re-import. Rekordbox then treats it as a new track (rekordbox only). Source: https://www.digitaldjtips.com/rekordbox-trick-cues-same-track/

## 9. Common mistakes and hard don'ts

### B1. Trainwrecks (beats drifting/clashing)
- DON'T: Let unmatched tempos play together — it creates a "rhythmic clash". — Source: https://dj.studio/blog/bad-dj-mixing-mistakes
- DO (recovery, in order of preference): (1) if caught early, pull the incoming back out and re-cue while the outgoing has time left — gone once the bad mix has run several bars; (2) echo/delay/reverb or echo freeze to fade the outgoing quickly; (3) HPF for bassline clashes, LPF for vocal/percussion clashes; (4) slam the next track in and kill the outgoing — crowds forgive within seconds if energy holds. — Source: https://www.digitaldjtips.com/5-tricks-to-recover-from-a-trainwreck/
- DON'T: Rely so fully on sync that you can't catch drift when sync or the beatgrid fails. — Source: https://digitaldjpool.com/blog/dj-mistakes-beginners-make/
- TIP: r/DJs commenter: mix went off-beat after forgetting to adjust BPM before transitioning; stick to skills you've mastered live. — Source: https://lr.us.psf.lt/r/DJs/comments/1e4uc11/mistakes_during_dj_set/ (search snippet only)

### B2. Clashing basslines
- DON'T: Run two basslines together: "Two kick drums and two lots of low end at once sound worse, not better." — Source: https://www.digitaldjtips.com/?p=2799229
- DO: Cut as much low end as possible from A before bringing in B's bass. — Source: https://djtechtools.com/2012/03/11/eq-critical-dj-techniques-theory/
- DON'T: Boost both basses past centre; two basslines at once is the usual cause of mud. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- DON'T: Expect EQ to fix a key clash; swapped basslines in different keys still clash. — Source: https://djtechtools.com/2012/03/11/eq-critical-dj-techniques-theory/
- DON'T: Play two drops at full low end in a double drop (phase cancellation). — Source: https://www.musicianwave.com/what-is-a-double-drop/

### B3. Clashing vocals
- DO: Overlap vocals only in instrumental sections (intros, outros, breakdowns); bring the new track in where it has no vocal and remove the old vocal before it returns. — Source: https://digitaldjpool.com/blog/dj-mistakes-beginners-make/
- DO: Mix out of the chorus, then bring the new track's first verse in as the outgoing chorus ends. — Source: https://mixedinkey.com/book/control-the-energy-level-of-your-dj-sets/
- DON'T: Layer vocal tracks in a house/tech blend — "will clash". — Source: https://wearecrossfader.co.uk/blog/how-pro-djs-mix-house-tech-how-its-done/
- TIP: When an instrumental with harsh mid riffs meets an incoming vocal, cut some mids from the instrumental — only enough to make space. — Source: https://djtechtools.com/2012/03/11/eq-critical-dj-techniques-theory/
- TIP: Vocals don't show on waveforms, so overlaps get missed if you mix by eye. — Source: https://forum.djtechtools.com/t/really-quick-question-about-phrase-mixing/34019 (search snippet only)

### B4. Overusing effects
- DON'T: Use more than one effect at a time without purpose; digitaldjpool's overuse example is a filter sweep every eight bars. — Source: https://digitaldjpool.com/blog/dj-mistakes-beginners-make/
- DON'T: Run more than one effect at 100%; the flanger is "one of the most overused DJ effects". — Source: https://djcoursesonline.com/dj-blog/2018/7/9/getting-dj-effects-to-work
- DON'T: Filter sweep every transition — it becomes predictable and the crowd hears the technique. — Source: https://www.mixgraph.io/learn/dj-transition-techniques
- TIP: "It is really easy to go overboard"; stick to a few effects you know well; filter "less is more". — Source: https://www.digitaldjtips.com/do-you-know-how-to-use-these-3-essential-dj-effects/
- DO: Learn fade, cut and bass swap before effects; no effect rescues a transition started at the wrong point. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- TIP: DJTT forum users: build exciting mixes without effects first; use sparingly or listeners find them annoying. — Source: https://forum.djtechtools.com/t/using-of-effects/66447 (search snippet only)
- TIP: r/Beatmatch "rule of thumbs" thread's top advice is "when in doubt, echo out"; a commenter joked it's "75% of my transitions". — Source: https://lr.sudovanilla.org/r/Beatmatch/comments/19942ck/djing_rule_of_thumbs (search snippet only)
- DON'T: Use energy-boost key jumps every transition or "you will lose its impact" (same logic as FX). — Source: https://wearecrossfader.co.uk/blog/3-dj-mixing-tutorials/
- [uncertain] How much echo out is too much: r/Beatmatch treats it as a fine fallback; Digital DJ Tips calls it a dead end; mixgraph says avoid it at peak energy. No source gives a numeric limit.

### B5. Playing too loud / in the red
- DON'T: DJ "in the red" — causes distortion; set each track's gain for consistent levels, master around the middle, let the PA supply loudness. — Source: https://digitaldjpool.com/blog/dj-mistakes-beginners-make/
- DO: Keep channel gains out of the red; meters stable through the bass swap. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- DON'T: Redline; watch meters, listen for distortion, turn down without losing floor energy. — Source: https://dj.studio/blog/bad-dj-mixing-mistakes
- TIP: Serato: red segments mean the limiter is engaged and degrading audio; keep levels out of the red at all times. — Source: https://support.serato.com/hc/en-us/articles/224966287 (search snippet only; fetch 403)
- TIP: djay: -6 dB headroom adds safety margin at the cost of output level. — Source: https://help.algoriddim.com/topic/using-djay/understanding-headroom-gain-and-the-limiter-in-djay (search snippet only)
- TIP: Pro systems are gain-staged so the DJ mixer is hitting just before the reds; pushing into the red only makes it sound worse. — Source: https://homedjstudio.com/gain-structure/ (search snippet only)

### B6. Rushing transitions / mixing too early / cutting the best part
- DON'T: Mix into the next track too quickly — sign of misreading the room or your lineup slot; start slow when the room is quiet. — Source: https://djcoursesonline.com/dj-blog/2021/8/2/3-common-mixing-mistakes
- TIP (counterpoint): You don't have to play full tracks; sometimes only "the most banging 45 seconds". — Source: https://djcoursesonline.com/dj-blog/2021/8/2/3-common-mixing-mistakes
- TIP: Quick YouTube-style mixing "is fecking annoying to the punters on the floor"; a mobile DJ lets songs play 2:30-3:30; another prefers ~2:00-2:15 but makes sure tracks "sound complete"; quick mixing is acceptable mainly in electro house, top 40, big room, party breaks; "for current hits, you better lettin it ride out". — Source: https://forum.djtechtools.com/t/rapid-fire-song-mixing-vs-start-to-finish-mixing/69958
- DON'T: Mix from a high-intensity section into an intro (momentum loss), or breakdown → another track's high-intensity section (too abrupt). — Source: https://mixedinkey.com/book/control-the-energy-level-of-your-dj-sets/
- TIP: Mix out of the chorus so the crowd gets the familiar payoff; let the chorus play through twice before mixing if needed. — Source: https://mixedinkey.com/book/control-the-energy-level-of-your-dj-sets/
- [uncertain] Track play length is genre-dependent; no source gives a universal minimum. No fetched source names "killing the drop" explicitly; the closest is the DJTT forum (crowd wants known tracks to play through; builds/breakdowns need room) and Mixed In Key's energy rules.

### B7. Mixing off-phrase
- DON'T: Mix out of phrase or cut tracks at the wrong moment; slow down and mix on the phrase. — Source: https://violetrecording.com/common-dj-mistakes-to-avoid/ (search snippet only)
- DO: Start the new track on the first beat of a 4-, 8- or 16-bar phrase; reset filters/echo before the next load. — Source: https://digitaldjpool.com/blog/dj-transitions-for-beginners/
- DON'T: Ignore phrasing — causes clashes. — Source: https://dj.studio/blog/bad-dj-mixing-mistakes
- DON'T: Engage echo mid-phrase. — Source: https://www.mixgraph.io/glossary/echo-out
- TIP: Count in 8-bar blocks from a phrase start; a 1-2 beat pickup intro will throw the count off. — Source: https://forum.djtechtools.com/t/tips-on-phrase-matching/49511 (search snippet only)

### B8. Too many bangers back-to-back / no dynamics
- DON'T: Play too many bangers too soon — leaves no room to build; build in stages with peaks and troughs rather than raising BPM every track; energy isn't only tempo. — Source: https://www.digitaldjtips.com/your-questions-how-do-i-keep-people-on-the-dancefloor/
- DON'T: Drop peak-time bangers in the opening slot; know your role in the lineup. — Source: https://www.digitaldjtips.com/6-top-mistakes-beginner-djs-make/ (search snippet only)
- TIP: Mixed In Key Energy Level 1-10: mix same level or one apart for smooth flow; peaks excite, valleys let the crowd breathe; don't play nonstop without a break. — Source: https://mixedinkey.com/book/control-the-energy-level-of-your-dj-sets/
- TIP: DJTT forum: don't pump out "climax after climax", but ~15 minutes of straight banging can work when the crowd has the energy. — Source: https://forum.djtechtools.com/t/how-do-you-keep-the-peak-energy-in-your-set-going-how-long-should-it-go-for/51168 (search snippet only)
- TIP: Roland: letting energy drop creates space for a higher-energy track later ("wave" shape). — Source: https://articles.roland.com/crafting-a-great-dj-set/ (search snippet only)

### B9. Ignoring the crowd
- DO: If a track is clearing the floor, mix out right away; set cue points at good mix-out points so you can bail quickly. — Source: https://www.digitaldjtips.com/10-more-mistakes-beginner-djs-make-that-pros-dont/
- DO: Use the screen to set up the next track, then look up; read the floor and keep a working groove instead of switching to a personal favourite that empties it. — Source: https://digitaldjpool.com/blog/dj-mistakes-beginners-make/
- DO: Focus on a group that's really into it; their energy spreads. — Source: https://www.digitaldjtips.com/your-questions-how-do-i-keep-people-on-the-dancefloor/
- DON'T: Play a rigid pre-planned set in exact order; pack a crate and read the crowd. — Source: https://www.digitaldjtips.com/6-top-mistakes-beginner-djs-make/ (search snippet only)
- TIP: Treat requests as suggestions; weight requests from people actually dancing. — Source: https://www.digitaldjtips.com/10-more-mistakes-beginner-djs-make-that-pros-dont/

### B10. No plan B track / letting the track run out (dead air)
- DO: Keep emergency floor-fillers you know work, separated and ready. — Source: https://www.digitaldjtips.com/10-more-mistakes-beginner-djs-make-that-pros-dont/
- DO: Carry a technical backup: mirror laptop / spare USBs, plus a pre-mixed 15-minute set on your phone; practise the failure plan. — Source: https://www.digitaldjtips.com/10-more-mistakes-beginner-djs-make-that-pros-dont/
- DO: When gear dies, the first job is to get music playing again (USB with 3-4 mixes across genres; one DJ keeps a 30-minute mix on the phone). — Source: https://www.digitaldjtips.com/your-questions-whats-the-best-worst-case-scenario-dj-backup-plan/ (search snippet only)
- DON'T: Start a brake/stop without the next record already running — the room gets "a silence it did not ask for". — Source: https://www.mixgraph.io/glossary/brake
- TIP: Echo out exists partly to give a tail to tracks that end cold with no outro. — Source: https://www.mixgraph.io/glossary/echo-out
- TIP: Loading onto the playing deck stops the current track (Serato) — a common way to cause silence. — Source: https://www.digitaldjtips.com/serato-tips-tricks-what-to-do-if-you-load-a-track-onto-the-playing-deck/ (search snippet only)
- [uncertain] No fetched source gives a rule like "always have the next track loaded N seconds before the end". The rule above is implied by the brake/echo-out sources only.

### B11. Not knowing the music / not preparing (supporting)
- DO: Learn every track; set cue points at good mix-out points. — Source: https://www.digitaldjtips.com/10-more-mistakes-beginner-djs-make-that-pros-dont/
- DO: Build crates by genre/energy/BPM/key; set cues before playing; record practice and review. — Source: https://digitaldjpool.com/blog/dj-mistakes-beginners-make/
- DON'T: Ignore key; beatmatched tracks can still clash harmonically (use Camelot). — Source: https://digitaldjpool.com/blog/dj-mistakes-beginners-make/

## 10. Signature techniques: James Hype

### Origins and philosophy
- TECHNIQUE: **The mashup as the core idea of DJing.** He describes DJing as "creating something greater than the sum of its parts." One of his first tricks was mixing a Notorious B.I.G. acapella over the instrumental of The Whispers' "And the Beat Goes On", with the two records beatmatched. — Source: https://www.headlinerhub.com/james-hype-wirral-tomorrowland.html [fetched]
- TECHNIQUE: **Acapella drops born from residency boredom.** On long residency nights he started thinking "let me try to play a little acapella there", and his style "was just kind of born from that". He is self-taught by trial and error, so his techniques are "probably a bit strange" compared with other DJs. — Source: https://edmhousenetwork.com/groovin-on-deck-james-hype-on-the-path-to-dj-greatness-classic-rock-music-spicy-margaritas-more-onboard-groove-cruise-2025/ [fetched]
- TECHNIQUE: **Exploring every CDJ function instead of doing simple A-to-B transitions.** Quotes: "What if I experiment with the CDJ and find out what all these functions do?" and "instead of doing a simple transition from this track into this track". He says his mixing is "quite different from 90% of people". He credits a residency of six nights a week, five to six hours a night. — Source: https://www.hiibiza.com/news/the-james-hype-hi-ibiza-interview [fetched]
- TECHNIQUE: **Basics automated so attention goes to ideas.** "The basics of mixing became second nature, which freed my brain to experiment with different ideas during sets." — Source: https://www.fazemag.de/james-hype-sync-skills-and-the-new-cdj-3000x/ [fetched]
- TECHNIQUE: **Tricks are highlights inside a journey, not the whole set.** Quotes: "I'm a DJ too, I build journeys. The tricks are highlights, not the entire show." He calls his sets "controlled chaos". He aims to give the crowd "something fresh without making it too unfamiliar." — Source: https://www.fazemag.de/james-hype-sync-skills-and-the-new-cdj-3000x/ [fetched]

### Cue and hot-cue techniques
- TECHNIQUE: **Cue-button stutter or play-stop trick.** "A lot of people have seen videos of me doing tricks with the cue button, which will play the song and then stop." In practice this means holding CUE previews the track from the cue point, and releasing it snaps back, which gives rhythmic stabs. — Source: https://www.headlinerhub.com/james-hype-wirral-tomorrowland.html [fetched]
- TECHNIQUE: **Gate cue / many momentary cues (CDJ-3000X).** "It lets me play the way I normally do with the cue button, but now I've got 10 of them instead of one. For someone who uses cues heavily, that's massive." He also said that "with the addition of the gate cue on the CDJ-3000x, the hot cue will also do the same thing", meaning a hot cue plays while held and stops on release. — Sources: https://www.fazemag.de/james-hype-sync-skills-and-the-new-cdj-3000x/ [fetched], https://www.headlinerhub.com/james-hype-wirral-tomorrowland.html [fetched]
- TECHNIQUE: **Extending breakdowns to fit an acapella; set hot cues on the fly; longer spinbacks.** Quotes: "Being able to set hot cues anytime, extend breakdowns, or take spinbacks further is really exciting." and "There's been a couple of times where I have wanted to extend the breakdown so I can drop the a cappella in." — Source: https://www.headlinerhub.com/james-hype-wirral-tomorrowland.html [fetched]. Digital DJ Tips' course description also names his "trademark skill in 'extending' breakdowns" and his "innovative use of acapellas". — Source: Digital DJ Tips course page https://1.digitaldjtips.com/hype-sale [search-snippet; fetch returned 403]
- TECHNIQUE: **"Hype Loops".** This is his named looping technique. It was used at Brooklyn Mirage 2022 to "hype the crowd into a frenzy" before dropping into a trance or rave classic. The mechanics (loop lengths, controls) are not described publicly; they are taught in his paid course. — Source: https://www.digitaldjtips.com/our-top-10-james-hype-moments-insane-dj-tricks-backstage-reveals/ [fetched]. **[uncertain]** No source gives the loop length or roll pattern.
- TECHNIQUE: **"The Forearm Trick".** A named non-scratch trick from an Instagram clip. The method is not described. — Source: https://www.digitaldjtips.com/our-top-10-james-hype-moments-insane-dj-tricks-backstage-reveals/ [fetched] **[uncertain mechanics]**

### Multi-deck use
- TECHNIQUE: **Four decks as standard.** Examples include a four-deck London Underground set posted before the spring 2020 lockdown. In the DJ Mag "How I DJ" episode (July 2021) he covers "mixing on four decks, creative use of EQ, loop and cue points, using in-ear headphones for monitoring". — Sources: https://www.digitaldjtips.com/our-top-10-james-hype-moments-insane-dj-tricks-backstage-reveals/ [fetched]; https://djmag.com/content/james-hype-how-i-dj [search-snippet]
- TECHNIQUE: **Extra decks as instant-access slots, not as simultaneous tracks.** For his 16-deck concept (four tables of four decks, four mixers, outputs summed, a Pro DJ Link workaround because Link supports only four players), he said "the point is not to play 16 tracks at once." Reports say the extra decks give quicker access to loops, samples, vocals and tracks. — Sources: https://musictech.com/news/music/james-hype-16-deck-dj-set-up-rig/ [fetched]; https://djmag.com/news/james-hype-teases-new-16-deck-dj-setup [search-snippet]
- TECHNIQUE: **Several elements kept loaded at once.** Coverage says he "regularly combines loops, acapellas, hot cues and live edits while keeping several elements ready throughout a performance." — Source: search-result summary of the 16-deck coverage, https://edmhousenetwork.com/james-hype-teases-new-16-deck-dj-setup/ [search-snippet]

### Live tempo jumps and surprise drops
- TECHNIQUE: **Big tempo shift into a classic as a surprise.** At Creamfields 2024 he moved from 130 to 137 BPM and dropped Camisra's "Let Me Show You". He called it "the best surprise for the crowd". — Source: https://www.beatportal.com/articles/686704-the-rise-of-pre-recorded-sets-a-look-through-james-hypes-perspective [fetched]
- TECHNIQUE: **Region-aware selection.** At Creamfields in the North West he "felt like I should play some of those records" (local classics), updated "sonically for 2025". On a South American tour he researched each region's most popular rappers and made remixes of their tracks to mix in. — Sources: https://www.headlinerhub.com/james-hype-wirral-tomorrowland.html [fetched]; https://wearecrossfader.co.uk/blog/5-lessons-james-hype/ [fetched]

### Preparation
- TECHNIQUE: **Plan the opening, improvise the rest.** He plans each set's opening to set the tone and organises playlists and acapellas in advance. "After the first three or four records, I'm ready to take the set on an adventure." He refuses pre-recorded sets. — Source: https://www.beatportal.com/articles/686704-the-rise-of-pre-recorded-sets-a-look-through-james-hypes-perspective [fetched]
- TECHNIQUE: **Rehearsed tricks.** Digital DJ Tips notes he puts "a TON of work behind the scenes planning and rehearsing all his tricks" (see his "Hard work vs the show" video). His opening routine from "Get Closer, London" became a course tutorial. — Source: https://www.digitaldjtips.com/our-top-10-james-hype-moments-insane-dj-tricks-backstage-reveals/ [fetched]
- TECHNIQUE: **Fast DJ-tool edits in Ableton.** He builds a club edit around a short acapella snippet (Modjo's "Lady (Hear Me Tonight)") in Ableton Live 12, finding notes by ear, adding a synth hook and building to a drop, in about 20 minutes. He then plays it in his set: "how simple it is for me to make the type of edits that I'm playing in my set every week." — Source: https://musictech.com/news/music/james-hype-make-new-track-20-minutes-ableton-live [fetched]
- TECHNIQUE: **Swap the kick to fix a track.** "The kick drum is everything in dance music. The best way to fix a shit track is to change the kick" (headline of his Lil Uzi Vert "I Just Wanna Rock" edit breakdown). — Source: https://www.musicradar.com/news/watch-james-hype-lil-uzi-vert-edit [fetched, headline only]
- TECHNIQUE: **Career built on mashups and weekly edits.** He started by mashing songs together and adding extra drums in Ableton, then released one remix a week on SoundCloud. — Sources: Reddit AMA r/electronicmusic 1fef9e2 (Sept 2024) [search-snippet; fetch blocked]; https://wearecrossfader.co.uk/blog/5-lessons-james-hype/ [fetched]
- TECHNIQUE: **Makes tracks for his sets and releases them immediately.** "I can make tracks designed for my DJ sets and release them straight away." — Source: https://www.headlinerhub.com/james-hype-wirral-tomorrowland.html [fetched]

### Gear
- CDJ-3000X: used with gate cue and smart cue. "I figured out a few different ways I can use the smart cue." He plays WAV/AIFF files from USB, sometimes needs "another USB mid-set", and is wary of relying on club internet for cloud play. — Sources: https://www.fazemag.de/james-hype-sync-skills-and-the-new-cdj-3000x/ [fetched]; https://www.headlinerhub.com/james-hype-wirral-tomorrowland.html [fetched]
- SYNC show (Hï Ibiza): CDJs linked to LED panels so his deck movements drive visuals in real time. — Source: https://www.fazemag.de/james-hype-sync-skills-and-the-new-cdj-3000x/ [fetched]
- Masterclass syllabus: DDJ-FLX4, DDJ-FLX10 and XDJ-RX3 lessons; "4 decks mixing: CDJ-3000 (4 lessons)"; "Sampling: DJS-1000 (4 lessons)" covering drum machines and creating melodies on the spot; "Rekordbox & softwares (2 lessons)". — Source: masterclass page at bol-159001-d392-ca01-0001-prod.v.bitsof.love/exclusive-masterclasses/james-hype [search-snippet; fetch failed with an expired certificate]. **[uncertain]** I could not confirm which brand hosts this page or whether he uses the FLX10 or Rekordbox live; the controller lessons may be for teaching only.
- **Not found:** any sourced statement on his use of real-time stems or vocal isolation, his mixer model (DJM-A9 or V10), or Serato use. **[uncertain / unsourced]**. Do not assume any of these.

### Crowd interaction
- Keep the floor dancing over personal favourites ("no one cares about your favourite tunes" at 4am), and read different crowds through open-format residencies. — Source: https://wearecrossfader.co.uk/blog/5-lessons-james-hype/ [fetched]
- Song knowledge is "a huge arsenal". This lets you "play to the room while also playing true to yourself." For mainstage audiences who may not know his sound, he plays "popular tracks and play them in my way". — Source: https://edmhousenetwork.com/groovin-on-deck-james-hype-on-the-path-to-dj-greatness-classic-rock-music-spicy-margaritas-more-onboard-groove-cruise-2025/ [fetched]
- Failure mode to avoid: at Printworks 2019 he "loaded my next track onto the deck that was already playing — there was no coming back." — Source: https://www.beatportal.com/articles/686704-the-rise-of-pre-recorded-sets-a-look-through-james-hypes-perspective [fetched]

### How an AI DJ could emulate James Hype (paraphrasing the sourced techniques only)
1. Keep 3 or more extra deck slots preloaded with acapellas, loops and samples as instant-fire layers, not as full tracks.
2. Layer an acapella over a beatmatched instrumental from a different track (his "first trick").
3. When an acapella needs room, extend the current breakdown by looping it, then drop the vocal in.
4. Use momentary "gate" hot cues (plays while held, stops on release) for rhythmic stabs. Support several gate cues per track.
5. Use looping as a tension builder before dropping a well-known classic.
6. Allow bold, deliberate tempo jumps (for example 130 to 137 BPM) into a surprise anthem.
7. Script the first 3 or 4 tracks and improvise afterwards based on the crowd.
8. Treat tricks as occasional highlights inside a set arc, not constant noise.
9. Pick locally relevant records for the region or venue.
10. Never load onto the playing deck. Lock the on-air deck.
11. Offline prep: auto-generate quick DJ-tool edits around an acapella snippet, and consider swapping the kick to upgrade weak tracks.

## 11. Signature techniques: David Guetta

### Philosophy: selection over mixing
- TECHNIQUE: **Prepared edits and mashups beat live improvisation for sound quality; selection is about 70% of the job.** "I can prepare mash-ups or edits ahead of time that would sound … better than if I did it live, but for me programming and selecting records according to the crowd is 70 per cent of the job." — Source: https://sg.news.yahoo.com/david-guetta-never-fakes-performing-100000402.html [fetched]
- TECHNIQUE: **Every record is edited and blended with parts of another.** "Every record I play, I will edit and use parts of another record to make it unique." "I'm not gonna play what you hear on the radio." His sets include unreleased music. — Source: https://www.nme.com/?p=1265064 [fetched]
- TECHNIQUE: **Beatmatching is trivial; the hard part is creating records and special mashups.** "It takes me maybe two seconds to mix two records." "What's difficult is to create the records or to make special mash-ups." He lists "playing with a cappellas" as part of DJing. "I love not knowing in advance all the records I am going to play." — Source: https://www.djtimes.com/2015/03/listen-up-david-guetta-edms-top-superstar-dj/ [fetched]
- TECHNIQUE: **Never pre-recorded; DJing means reading the crowd.** "I've never played a pre-recorded set." "DJ-ing is about reading the crowd and connecting to them." — Source: https://musictech.com/news/industry/david-guetta-deadmau5-pre-recorded-dj-sets [fetched]
- TECHNIQUE: **Look up at the crowd.** He criticises DJs who keep their heads down or play for the camera, saying entertaining people means reading them, which you can't do without looking. — Source: https://musictech.com/news/music/david-guetta-dj-mistake-social-media/ [fetched]
- TECHNIQUE: **Improvise like a DJ, not a band.** Quotes: "A DJ improvises and has to read the venue, unlike a band stuck to a setlist." "A great set balances nostalgia, bangers, and fresh tracks. You move the crowd while keeping them surprised." "My role is to orchestrate the party, to guide the collective energy." — Source: https://au.rollingstone.com/?p=90305 [fetched]

### Edits, mashups and studio-to-set loop
- TECHNIQUE: **Remix from scratch in Ableton, then a two-record mashup.** He builds a remix in Ableton and plays it out, then makes a mashup "mixing two records together in a cohesive and workable way", using iZotope Neutron to clean the mix and give vocals more space. The piece says each set is built this way. — Source: https://sonicstate.com/news/2021/07/14/david-guetta-on-making-a-remix [fetched]
- TECHNIQUE: **Future rave re-edits of his own hits.** DJ Mag video of him making a future rave edit of "Titanium" in Ableton Live (stock plugins, Serum). This is a re-edit of his own vocal hit in a newer sound. — Source: https://djmag.com/news/david-guetta-create-future-rave-titanium-edit-scratch [search-snippet]
- TECHNIQUE: **Same-day test loop.** "In Ibiza, I'll work on music in the morning, then test a track that same night in front of thousands." — Source: https://au.rollingstone.com/?p=90305 [fetched]. An Italian Rockol interview reportedly says he notes crowd reactions on a notepad during shows and then fixes the track in the studio. — Source: https://www.rockol.it/news-201799/midem-parla-david-guetta [search-snippet; 403]

### Future Rave (with MORTEN): energy design
- TECHNIQUE: **Fill the festival gap between underground cool and EDM energy.** In the 2019 DJ Mag profile he says festival DJs choose between "being cool and playing underground, but not giving the crowd the energy they need" and dated classic EDM. Future rave with MORTEN is his answer. — Source: https://djmag.com/top100djs/2019/3/David-Guetta [search-snippet]
- TECHNIQUE: **The sound itself.** Guetta: "playing underground music that was cool, but did not have the level of energy that EDM used to give us"; he was "trying to find a feeling that I had when we were playing those '90s raves". MORTEN: "We take a lot of sounds and techniques from the underground… We use emotions from trance music." Guetta: "every time we play those records, it's completely killing the dance floor." — Source: https://dancingastronaut.com/2020/07/david-guetta-and-morten-are-throwing-a-new-rave-qa/ [fetched]

### Set structure, festival vs club
- TECHNIQUE: **Festival equals show; sustained peak.** "What we do at all of those is give a show… you just have to maintain that for a crazy 90-minute set." Clubs are "different, and I love it". He describes a breakdown where "people are feeling like they're in a tunnel" and watching "the eyes of each person… when I am dropping a record." — Source: https://www.djtimes.com/2015/03/listen-up-david-guetta-edms-top-superstar-dj/ [fetched]
- TECHNIQUE: **Club sets for hardcore fans vs festival "concert".** He framed the EDC festival show as "This is a show, this is like a concert." — Source: https://www.rollingstone.com/music/music-news/david-guetta-swedish-house-mafia-storm-electric-daisy-carnival-67147/ [search-snippet; paywall redirect]
- TECHNIQUE (observed, reviewer): **Arc and crowd-work at Ushuaïa 2019 opening.** He opened with a trance-like sound, then moved to EDM drops and his hits ("When Love Takes Over", "Sexy Bitch"). He took the mic to push the crowd on "Jump". He inserted a Jack Back techno/house stretch, and played a surprise mashup of Rebuke's "Along Came Polly" with Cardi B's "Bodak Yellow" (underground instrumental plus pop/hip-hop vocal). — Source: https://www.ibiza-spotlight.com/magazine/2019/06/it-was-big-opening-night-david-guetta-ushuaia [fetched]

### Gear
- CDJs over laptops: "Yeah, CDJs — they're the best. I don't really like working with computers." He produces in Logic and Ableton, and has used Ableton Push live (2015). — Source: https://www.djtimes.com/2015/03/listen-up-david-guetta-edms-top-superstar-dj/ [fetched]
- Rekordbox and Pioneer: "I'm using Rekordbox and Pioneer to play" (Coachella 2015). After a laptop crash he played from USBs in random order, "scrolling to look for the records I wanted to play next." — Source: https://musicfeeds.com.au/?p=120667 [fetched]
- CDJ-3000 Key Sync / key adapt: in the Top 100 winner's set he used CDJ-3000s, a Pioneer DJS sampler and a Roland TB-303. He said key adapt replaced re-keying tracks in Ableton, which now takes "just by pressing a button". The DJ Mag "How I DJ" episode (July 2021) demos his hybrid setup, key sync and creative FX. — Sources: https://djmag.com/features/inside-david-guettas-incredible-top-100-djs-winners-set [search-snippet]; https://djmag.com/content/david-guetta-how-i-dj [search-snippet]
- WIRED "Tech Support" (July 2025) chapters include "DROP THE BEAT", "How do you read the crowd when the club isn't vibing?", "Playing festivals vs. clubs", "How David Guetta makes a DJ set" and "Jogwheels". His answers were not retrievable. A summary says he notes that beatmatching is now easy but festival-set preparation is crucial. — Source: https://sonicstate.com/news/2025/07/14/dj-tech-support-david-guetta [fetched, chapters only]

### Not found or unverified
- **"One More Time" crowd moments:** no source found linking Guetta to such a moment. **[unsourced, do not use]**
- **"Tracks played short" or exact per-track durations:** no source found. **[unsourced]**
- **Acapellas of his own hits over other instrumentals:** not stated directly. The closest sourced points are "every record I play, I will edit and use parts of another record", "playing with a cappellas", and the Titanium future rave re-edit. That he specifically layers his own acapellas over other instrumentals is an inference. **[uncertain]**
- A 2012 Magnetic Mag piece questioned his Tomorrowland mixer use. This is a fan observation and was disputed. — https://magneticmag.com/2012/08/first-steve-angello-now-david-guetta-is-questioned-about-faking-it-during-tomorrowland-festival-in-belgium/ **[uncertain]**

### How an AI DJ could emulate David Guetta (paraphrasing the sourced techniques only)
1. Weight track selection and order over transition complexity (his "70% of the job"). Keep transitions simple and fast.
2. Prefer pre-rendered edits and mashups (made offline, cleaned and with vocal space carved) over risky live layering when sound quality matters.
3. Make most played records edited versions that borrow parts of another record, rather than radio versions.
4. Use key sync on every blend so harmonic clashes don't need offline re-keying.
5. Festival mode: sustain peak energy for about 90 minutes, mixing future-rave-style tracks (techno synths, trance emotion, EDM-level energy) with a few hits. Club mode: more freedom.
6. Balance nostalgia, bangers and fresh tracks, and insert surprises (an unexpected underground-plus-pop-vocal mashup, a genre detour such as the Jack Back techno stretch).
7. Use crowd feedback as a live signal ("read the crowd"), and log reactions per track so edits can be revised later (his same-day test loop).
8. Don't lock a full playlist in advance. Choose the next track live from a prepared pool.
9. Use breakdown "tunnel" moments before drops as the main tension device.

---

## Index of [uncertain] items

Every rule tagged [uncertain] above, in one place, for review. Each line is cut to its opening words; the full text and sources are in the topic section.

- **Phrasing and structure:** [uncertain] Canonical phrase length. Digital DJ Tips says "bars are grouped into phrases of eight" (https://www.digitaldjtips.com/?p=2799229). Wikipedia says most music is built from 16-bar phrases (https://en.wikipedia.org/wiki/Phrasing_(DJ), and the article…
- **Phrasing and structure:** [uncertain] Single "typical" blend length. No source gives one. Digital DJ Tips and the We Are Crossfader house guide center on 8-16 bars. A Spotify Community thread says Spotify's Mix limits transitions to 8 bars, and a user there notes that trance and techno…
- **Beatmatching, tempo changes and BPM jumps:** [uncertain] The "safe" range without keylock varies by source: ±2–3% (DJTT forum, DDJT "some people"), ±4–5% (DDJT), ±6% (several forum posters). No source tested this. All are rules of thumb.
- **Beatmatching, tempo changes and BPM jumps:** [uncertain] When keylock artifacts become audible depends on the engine and the material. Sources give ~5% (old Master Tempo, DJTT), ~6% (DDJT), up to ~30% before failure (Traktor, DJTT 2014). Modern engines are likely better, but no current test was found.
- **Beatmatching, tempo changes and BPM jumps:** [uncertain] The other DDJT article calls half/double "an extreme technique more suited to lounges, bars and the radio than a dancefloor", while the half/double article calls it a favourite trick. — Source: https://www.digitaldjtips.com/how-to-change-tempo-dj-s…
- **Beatmatching, tempo changes and BPM jumps:** [uncertain] Whether sync is "cheating" is opinion. Sources agree only that learning manual beatmatching is worthwhile as a fallback.
- **Harmonic mixing:** [uncertain] The +7 (semitone) and +2 (whole tone) moves are not a contradiction. They are different sizes of the same "boost" idea. But MIK's current workflow page lists only +2, while the older Book lists both and calls +2 "the best" and safer. A search snipp…
- **Harmonic mixing:** [uncertain] One poster says "±6% is exactly one whole key". It is actually ~5.95%, and a "semitone", not a whole tone. Treat forum phrasing loosely.
- **Harmonic mixing:** [uncertain] A 2011 Ableton forum poster argues that anything except white noise and the shortest clicks is pitched (tuned kicks, toms, 808s). So "drums-only" is not automatically key-neutral. — Source (search-only): https://forum.ableton.com/viewtopic.php?p=13…
- **EQ technique during transitions:** ### A2. How fast the swap is: instant vs gradual [uncertain: sources disagree; genre-dependent]
- **EQ technique during transitions:** [uncertain] Partial cuts: homedjstudio says "never sharply cut an EQ to say 50%" and recommends a gradual fade or a full kill; violetrecording says don't ride the low partway. Gradual swaps by definition pass through partial positions, so read this as "don't p…
- **EQ technique during transitions:** [uncertain] How strict the rule is: homedjstudio allows a small boost ("nudge it up if it sounds okay as long as you stay away from the red"), while Digital DJ Tips and the venue advice in the DDJT reader Q&A say cut only.
- **EQ technique during transitions:** [uncertain] DJM-900NXS2 isolator kill depth: some retail spec listings say "-∞ ~ +6 dB" and others say "-8 ~ +6 dB" (search snippets: scan.co.uk, djcenter.ee, pioneermalaysia.com). The official manual page fetched did not state it.
- **EQ technique during transitions:** [uncertain] Which mode sounds better is a matter of taste. A DJTT forum thread on the DJM-750MK2 has users split between isolator mode and normal EQ (search snippet only, not fetched: https://forum.djtechtools.com/t/djm-eq-curve/76660).
- **Transition types and when each fits:** [uncertain] Beat value: Digital DJ Tips / digitaldjpool say 1/2 or 1 beat; mixgraph says quarter or eighth note; digitaldjpool quotes Native Instruments as listing 1/16, 1/4, 1/2 as common. 3/4-beat (dotted-eighth) echo appears in Digital DJ Tips' creative dem…
- **Transition types and when each fits:** [uncertain] When it fits: mixgraph says avoid echo out at peak energy because it temporarily deflates the room; Jazzy Jeff (DJcity) uses it often. Digital DJ Tips ("Stop Using Echo Out") calls it "a dead end" because once triggered "you've lost control of it"…
- **Transition types and when each fits:** [uncertain] Direction: digitaldjpool puts HPF on the outgoing; mixgraph puts LPF on the outgoing and HPF on the incoming. Both are presented as valid.
- **Transition types and when each fits:** [uncertain] The request's exact 1 → 1/2 → 1/4 → 1/8 sequence: sources describe "halve each step" (homedjstudio from 4 beats; Crossfader from 1 beat) but no fetched source prescribes how many bars before the drop to start or how long each step lasts.
- **Transition types and when each fits:** [uncertain] Decay length: djcoursesonline example 10 s vs mixgraph ~1-2 s. Both are example settings, not standards.
- **Transition types and when each fits:** [uncertain] Sources directly conflict: Mixed In Key says don't mix over breakdowns; mixgraph and DJ.Studio teach mixing in them; DJTT forum users skip them for floor energy. Likely genre-dependent (trance/progressive vs club tech house).
- **Gain staging and avoiding clipping:** [uncertain] What the LEDs mean in dBFS: a DJTT forum user, quoting a mixer manual, says aim channels at 0 dB with +6 dB peaks (https://forum.djtechtools.com/t/xone-92-sound-levels/75344). Other forum users claim the top LED on Pioneer digital DJMs is the hard…
- **Gain staging and avoiding clipping:** [uncertain] Auto-gain: NI recommends disabling Traktor's Autogain because it "can cause unwanted clipping or limiting" (https://support.native-instruments.com/support/solutions/articles/69000879489-digital-djing-and-sound-quality-handling-levels-in-traktor). A…
- **Gain staging and avoiding clipping:** [uncertain] Pushing the master into a limiter: DJTT (2008) says it is acceptable "as long as you have a limiter or compressor on" but warns that hard clipping causes "pumping and breathing" (https://djtechtools.com/2008/08/29/dont-crash-the-plane-follow-these-…
- **Gain staging and avoiding clipping:** [uncertain] Earplug attenuation numbers (12 to 24 dB; "at least 17 dB, over 23 dB over-isolates") came only from earplug-retailer review sites in search snippets and were not verified. No fetched source gives an official dB SPL / time exposure table. NIOSH/OSH…
- **Set building and energy flow:** TIP: Dubspot tracks kick loudness across the opener: about -10 dB early, -7 dB in the middle, -5 dB in the final stretch. Roll off the bass early, use longer transitions and leave space. [uncertain: only one source gives these numbers] Source: https://blog.dub…
- **Set building and energy flow:** [uncertain] Closing energy: Digital DJ Tips (8-hour set) recommends winding down with slower tracks. Ferry Corsten builds his sets toward "a big euphoric ending" (https://www.digitaldjtips.com/how-to-choose-tracks-ferry-corsten/). Dubspot calls the closing slo…
- **Set building and energy flow:** [uncertain] Gradual BPM ramps: A vendor guide (mixgraph.io) suggests about +1 BPM per transition, for example 122 to 130 over 10 tracks, and holding BPM steady inside energy blocks. It also says to peak just before the end of a set, not at the end. Only a sear…
- **Set building and energy flow:** [uncertain] No fixed rule. Sources range widely:
- **Set building and energy flow:** [uncertain] How to react to an emptying floor:
- **Set building and energy flow:** [uncertain] BPM vs perceived energy: a laid-back set can run at 130 BPM and an energetic one at 126. "It's all in the tracks, not in the stats" (Michielygil). Mixed In Key also treats energy as independent of BPM. So a BPM ramp is a weak proxy for energy, and…
- **Set building and energy flow:** [uncertain] Set length:
- **Cue points, hot cues, loops and track prep:** [uncertain] Cue slot limits. digitaldjpool says rekordbox stores "up to 16 Hot Cues and 10 memory cues", Serato 8, Traktor 8, VirtualDJ 8 by default (https://digitaldjpool.com/blog/hot-cues-for-djs/). We Are Crossfader says "up to 8" hot cues (https://wearecro…
- **Cue points, hot cues, loops and track prep:** [uncertain] Color meaning. Sources conflict. Blue means mix zone (digitaldjpool), breakdown (djcues), breaks (zzounds) or drop (We Are Crossfader's example of Pink intro, Blue drop, Green outro). Red means drop (digitaldjpool, djcues) or build start (zzounds).…
- **Cue points, hot cues, loops and track prep:** [uncertain] Serato auto-loop range. Serato's support page is described in search results as "1/32 to 32 bars", while Serato DJ Lite is "1 bar to 8 bars" (https://support.serato.com/hc/en-us/articles/226382007-Auto-Looping). The page returned 403, so the unit (…
- **Cue points, hot cues, loops and track prep:** [uncertain] Phrase-analysis accuracy. A VirtualDJ forum user (DJ VinylTouch) calls phrase detection "highly error-prone", says it mostly guesses from frequency activity, usually needs manual correction and is mainly useful for DMX lighting. User groovindj note…
- **Cue points, hot cues, loops and track prep:** [uncertain] Mixed In Key energy scale. The 2015 Digital DJ Tips review describes Low / Medium / High energy levels (https://www.digitaldjtips.com/mixed-key-7-brings-auto-cue-points-serato-traktor/). Current Mixed In Key and Serato pages describe a 1-10 scale (…
- **Common mistakes and hard don'ts:** [uncertain] How much echo out is too much: r/Beatmatch treats it as a fine fallback; Digital DJ Tips calls it a dead end; mixgraph says avoid it at peak energy. No source gives a numeric limit.
- **Common mistakes and hard don'ts:** [uncertain] Track play length is genre-dependent; no source gives a universal minimum. No fetched source names "killing the drop" explicitly; the closest is the DJTT forum (crowd wants known tracks to play through; builds/breakdowns need room) and Mixed In Key…
- **Common mistakes and hard don'ts:** [uncertain] No fetched source gives a rule like "always have the next track loaded N seconds before the end". The rule above is implied by the brake/echo-out sources only.
- **Signature techniques: James Hype:** TECHNIQUE: "Hype Loops". This is his named looping technique. It was used at Brooklyn Mirage 2022 to "hype the crowd into a frenzy" before dropping into a trance or rave classic. The mechanics (loop lengths, controls) are not described publicly; they are taugh…
- **Signature techniques: James Hype:** TECHNIQUE: "The Forearm Trick". A named non-scratch trick from an Instagram clip. The method is not described. — Source: https://www.digitaldjtips.com/our-top-10-james-hype-moments-insane-dj-tricks-backstage-reveals/ [fetched] [uncertain mechanics]
- **Signature techniques: James Hype:** Masterclass syllabus: DDJ-FLX4, DDJ-FLX10 and XDJ-RX3 lessons; "4 decks mixing: CDJ-3000 (4 lessons)"; "Sampling: DJS-1000 (4 lessons)" covering drum machines and creating melodies on the spot; "Rekordbox & softwares (2 lessons)". — Source: masterclass page at…
- **Signature techniques: James Hype:** Not found: any sourced statement on his use of real-time stems or vocal isolation, his mixer model (DJM-A9 or V10), or Serato use. [uncertain / unsourced]. Do not assume any of these.
- **Signature techniques: David Guetta:** Acapellas of his own hits over other instrumentals: not stated directly. The closest sourced points are "every record I play, I will edit and use parts of another record", "playing with a cappellas", and the Titanium future rave re-edit. That he specifically l…
- **Signature techniques: David Guetta:** A 2012 Magnetic Mag piece questioned his Tomorrowland mixer use. This is a fan observation and was disputed. — https://magneticmag.com/2012/08/first-steve-angello-now-david-guetta-is-questioned-about-faking-it-during-tomorrowland-festival-in-belgium/ [uncertai…

---

## Research agents' encoding notes (synthesis, not sources)

These two notes were written by the research passes as a summary of the sourced rules above. They are not new claims; Phase 3 cites the sourced rules, not these.

### Tempo and key (from research B)

- Default stretch limit per track: |Δ| ≤ 5%. Prefer ≤ 3% without keylock. Allow up to ~6% with keylock. Above that, switch to a cut, echo-out, breakdown, or half/double technique rather than stretching.
- For a transition A→B at different BPMs, meet at the midpoint, then ride B back toward its native BPM over roughly the next minute, or about 1 BPM per 30 s.
- Half/double candidates: ratios of 2.0 or 0.5 (within the stretch limit) are treated as compatible tempos.
- Key score: same = best; ±1 or A↔B = safe; +2 = energy boost (rare); +7 = +1 semitone (boost, mix quickly); −5 = Jaws (rare); diagonal (e.g. 8B→7A) and tritone (±6) = avoid during melodic overlap.
- When keylock is off, shift the effective key by round(12·log2(1+Δ%)) semitones, i.e. 7 Camelot steps per semitone, before scoring.
- Relax the key penalty when the overlap is drums-only or atonal, but still penalise clashing tuned bass and 808s.

### EQ and gain (from research C)

- Default transition: cut the incoming LOW fully, bring it in highs-first, trade MIDs, then swap LOWs on a phrase downbeat (8/16/32-bar boundary). Make the swap instant for house/techno "EQ swap" styles, or gradual over 8 to 16 bars ("seamless blend") when the outgoing bass is heavier or the genre is trance/prog/deep. Never have both LOWs at full.
- Never boost above neutral (or at most about +1 o'clock). Return any boosted band to neutral.
- Gain: normalise each track so its loudest section peaks in the orange (about +3 to +6 on the DJM-style scale, average about 0) and never clips. During overlap, the summed master must stay out of the red, so reduce the outgoing fader or trim as the incoming one rises. Keep master fixed for the session, use the limiter only as a safety net, and never let the level ratchet up over the night.

---

## Sources, by research pass

### Phrasing, cues and prep

#### Topic A (phrasing and structure)
Fetched:
1. https://en.wikipedia.org/wiki/Phrasing_(DJ) (the article cites no sources, so weak)
2. https://dj.studio/blog/phrasing-dj-mixing
3. https://www.digitaldjtips.com/?p=2799229 (The Only Five DJ Transitions You'll Ever Need)
4. https://www.digitaldjtips.com/questions-superstar-djs-make-fast-mixes-sound-great/
5. https://wearecrossfader.co.uk/blog/learning-to-listen-like-a-dj/
6. https://wearecrossfader.co.uk/blog/3-ways-to-mix-house-music/
7. https://wearecrossfader.co.uk/blog/mix-like-a-techno-dj-3-ways-to-mix-techno/
8. https://djtechtools.com/2014/11/16/how-to-dj-101-why-you-must-understand-phrasing/
9. https://djtechtools.com/2015/10/22/phrase-mixing-throwback-thursday-dj-technique/
10. https://forum.djtechtools.com/t/question-about-mixing-on-the-fly/41838
11. https://www.mixgraph.io/glossary/intro
12. https://www.mixgraph.io/learn/vocal-mixing-guide
13. https://djcity.com.au/blog/radio-edit-vs-original-vs-extended-versions-of-music-tracks/

Search snippets only: forum.djtechtools.com/t/really-quick-question-about-phrase-mixing/34019 ; forum.djtechtools.com/t/tips-on-phrase-matching/49511 ; digitaldjtips.com/users/2shae/replies/ ; forum.ableton.com/viewtopic.php?p=1269479 ; community.spotify.com (Mix 8-bar limit) ; mixgraph.io/mixing-guide/transitions/minimal-techno-to-house

**Topic A count: 13 fetched (12 not counting Wikipedia), plus 6 search-snippet sources.**

#### Topic B (cues, loops, prep)
Fetched:
1. https://wearecrossfader.co.uk/blog/hot-cues-complete-guide/
2. https://digitaldjpool.com/blog/hot-cues-for-djs/
3. https://www.digitaldjtips.com/rekordbox-dj-tips-tricks-hot-cue-tips-for-beginners/
4. https://www.digitaldjtips.com/?p=2752659 (Beat Jump for beatless intros, Serato)
5. https://www.digitaldjtips.com/mixed-key-7-brings-auto-cue-points-serato-traktor/
6. https://www.digitaldjtips.com/rekordbox-trick-cues-same-track/
7. https://wearecrossfader.co.uk/blog/dj-looping-guide/
8. https://londonsoundacademy.com/blog/rekordbox-beat-grid-tips
9. https://mixedinkey.com/?p=29235 (Mixed In Key rekordbox cue workflow, vendor)
10. https://pypi.org/project/djcues/ (third-party tool, heuristics only)
11. https://virtualdj.com/forums/257055/Wishes_and_new_features/Phrase_Analysis.html
12. https://forum.djtechtools.com/t/how-do-you-arrange-your-cues/8363
13. https://forum.djtechtools.com/t/question-about-mixing-on-the-fly/41838 (shared with A)

Search snippets only (pages returned 403 or 404, or weren't fetched): rekordbox.com/en/feature/djing/ ; support.serato.com Auto Looping and Quantize pages ; help.algoriddim.com loops ; blog.zzounds.com setting-hot-cue-points ; music.loop.fans rekordbox AI review ; community.algoriddim.com/t/better-waveforms ; serato.com/dj/expand-your-setup/mixedinkey ; violetrecording.com loops

**Topic B count: 13 fetched, plus 8 search-snippet sources.**

Note: no Reddit (r/DJs, r/Beatmatch) threads came back in search results, so the forum perspective comes from the DJTechTools, VirtualDJ and Ableton forums instead. Official Pioneer and Serato manual pages couldn't be fetched (404 and 403), so vendor claims rely on search snippets.

### Tempo and harmonic

#### Topic A (tempo/beatmatching): fetched
1. https://www.digitaldjtips.com/7-insider-tips-making-exciting-tempo-changes-djing/
2. https://www.digitaldjtips.com/?p=2183461 (How far should I deviate from original BPM)
3. https://www.digitaldjtips.com/how-to-change-tempo-dj-sets/
4. https://digitaldjtips.com/?p=2753810 (half and double time)
5. https://www.digitaldjtips.com/stop-dont-spin-on-cdjs-until-youve-checked-these-5-settings/
6. https://www.digitaldjtips.com/keylocking-dj-beginners/
7. https://www.digitaldjtips.com/your-questions-why-is-sync-a-dirty-word/
8. https://forum.djtechtools.com/t/maximum-bpm-deviation-from-original/70851
9. https://forum.djtechtools.com/t/mixing-in-key-how-to-figure-out-pitch-of-song-that-you-pitch-up-down/60864
10. https://djtechtools.com/2014/03/16/keylock-in-dj-softwares-compared-serato-dj-traktor-pro-virtual-dj
11. https://forum.djtechtools.com/t/tips-for-mixing-different-genres-or-making-bpm-jumps/31218
12. https://www.mixcloud.com/blog/2026/03/25/should-djs-be-using-the-sync-button
13. https://blog.dubspot.com/harmonic-mixing-w-dj-endo-part-1 (tempo ±6% note)

#### Topic A: search-only (lower confidence)
- https://wearecrossfader.co.uk/blog/3-easy-transitions-to-mix-any-genre/
- https://forum.djtechtools.com/t/switching-from-140-bpm-down-to-128-bpm-need-help/64330
- https://community.enginedj.com/t/key-lock-background-phased-sound/28737
- https://www.mixgraph.io/tools/half-time-double-time
- https://www.mixgraph.io/glossary/key-lock
- https://djclass.net/learn/when-to-use-sync
- https://m.alza.cz/EN/pioneer-cdj-350-black-d472367.htm
- https://forum.djtechtools.com/t/keylock/8132
- https://forum.ableton.com/viewtopic.php?p=217106
- https://community.algoriddim.com/t/inconsistent-handling-of-half-double-bpm-mixing-in-djay/35234

#### Topic B (harmonic): fetched
1. https://mixedinkey.com/workflows/how-to-use-the-camelot-wheel/
2. https://mixedinkey.com/Book/Use-Advanced-Harmonic-Mixing-Techniques/
3. https://mixedinkey.com/wiki/how-harmonic-mixing-improves-your-dj-sets/
4. https://mixedinkey.com/workflows/avoid-clashing-keys-in-a-dj-mix/
5. https://blog.dubspot.com/harmonic-mixing-w-dj-endo-part-1
6. https://forum.djtechtools.com/t/harmonic-mixing-am-i-missing-something/32958
7. https://forum.djtechtools.com/t/how-much-pitch-change-til-the-key-changes/47099
8. https://djtechtools.com/2010/03/23/to-key-or-not-to-key
9. https://www.digitaldjtips.com/to-mix-in-key-or-not/
10. https://www.digitaldjtips.com/4-ways-harmonic-mixing-can-rescue-your-dj-sets/
11. https://www.skilzdjacademy.com/post/2015-4-22-advanced-harmonic-mixing-techniques
12. https://www.digitaldjtips.com/keylocking-dj-beginners/ (6% = 1 semitone)

#### Topic B: search-only (lower confidence)
- https://forum.djtechtools.com/t/camelot-wheel-using-traktors-new-open-key-notation/53772
- https://forum.ableton.com/viewtopic.php?p=1309105
- https://www.mixgraph.io/tools/pitch-tempo
- https://forum.djtechtools.com/t/mixing-in-key-basic-questions/48259
- https://www.musicradar.com/news/harmonic-mixing

#### Counts
- Topic A: 13 fetched sources, across 5 distinct publishers or communities (Digital DJ Tips, DJ TechTools articles, DJ TechTools forum, Mixcloud, Dubspot), plus 10 search-only.
- Topic B: 12 fetched sources, across 6 distinct publishers or communities (Mixed In Key, Dubspot, DJ TechTools articles, DJ TechTools forum, Digital DJ Tips, Skilz DJ Academy), plus 5 search-only.
- Gap: no Reddit (r/DJs, r/Beatmatch) threads surfaced in search, and no official Pioneer, Rekordbox, Serato, or NI manual page was fetched. The CDJ ranges come from DDJT and spec pages.

### EQ and gain

#### Topic A (EQ technique): 13 distinct sources
1. https://violetrecording.com/how-to-eq-mix-as-a-dj/
2. https://www.setflow.app/blog/dj-transitions-how-to-mix-between-songs
3. https://djcoursesonline.com/dj-blog/2018/6/26/the-performance-approach-to-eqing-2
4. https://dj.studio/blog/dj-eqmixing
5. https://homedjstudio.com/dj-eqing/
6. https://wearecrossfader.co.uk/blog/3-ways-to-mix-house-music/
7. https://forum.djtechtools.com/t/question-from-a-newb-on-mixing-technique/52734
8. https://www.digitaldjtips.com/big-eq-trap-new-djs/
9. https://www.digitaldjtips.com/do-you-know-how-to-use-these-3-essential-dj-effects/
10. https://djtechtools.com/2011/12/11/an-introduction-to-mixing-with-dj-isolator-mixers
11. https://manualsnet.com/pioneer/djm-900nxs2 (Pioneer DJM-900NXS2 operating instructions)
12. https://support.native-instruments.com/support/solutions/articles/69000879489-digital-djing-and-sound-quality-handling-levels-in-traktor
13. https://virtualdj.com/articles/how-to-balance-dj-levels and https://virtualdj.com/articles/what-causes-dj-clipping (VirtualDJ, counted once)
- Snippet-only (not fetched): musicradar.com EQ/filter tricks; thedjhookup.com DJM-V10 spec; forum.djtechtools.com/t/djm-eq-curve/76660

#### Topic B (Gain staging and loudness): 14 distinct sources
1. https://www.digitaldjtips.com/a-practical-guide-to-volume-settings-for-djs/
2. https://www.digitaldjtips.com/untitled/ ("Is It Really So Bad To DJ In The Red?")
3. https://www.digitaldjtips.com/7-ways-djs-can-protect-their-hearing/
4. https://djtechtools.com/2008/08/29/dont-crash-the-plane-follow-these-rules
5. https://djtechtools.com/2015/01/25/what-you-need-to-know-about-protect-your-hearing
6. https://support.native-instruments.com/support/solutions/articles/69000879489-digital-djing-and-sound-quality-handling-levels-in-traktor
7. https://help.algoriddim.com/topic/using-djay/understanding-headroom-gain-and-the-limiter-in-djay
8. https://virtualdj.com/articles/what-causes-dj-clipping
9. https://virtualdj.com/articles/how-to-balance-dj-levels
10. https://homedjstudio.com/gain-structure/
11. https://manualsnet.com/pioneer/djm-900nxs2
12. https://serato.com/latest/blog/18499/djlife-ear-protection
13. https://support.serato.com/hc/en-us/articles/224966287 (search snippet only; 403 on fetch)
14. https://forum.djtechtools.com/t/xone-92-sound-levels/75344
- Lower-weight opinion piece: https://midnightrebels.com/why-redlining-dj-mixer-destroys-club-sound-system-dynamics/

Not reachable: reddit.com (blocked for the search/fetch user agent); rekordbox limiter documentation (none found); the official Pioneer PDF at azur.novelty.fr (404).

### Transitions and mistakes

#### Fetched and read
1. https://www.digitaldjtips.com/how-to-use-echo-when-djing/
2. https://www.digitaldjtips.com/do-you-know-how-to-use-these-3-essential-dj-effects/
3. https://www.digitaldjtips.com/stop-using-echo-out/
4. https://www.digitaldjtips.com/how-to-dj-with-acapellas/
5. https://www.digitaldjtips.com/?p=2799229 (The Only Five DJ Transitions You'll Ever Need)
6. https://www.digitaldjtips.com/5-tricks-to-recover-from-a-trainwreck/
7. https://www.digitaldjtips.com/10-more-mistakes-beginner-djs-make-that-pros-dont/
8. https://www.digitaldjtips.com/your-questions-how-do-i-keep-people-on-the-dancefloor/
9. https://digitaldjpool.com/blog/dj-transitions-for-beginners/
10. https://digitaldjpool.com/blog/dj-mistakes-beginners-make/
11. https://djtechtools.com/2012/03/11/eq-critical-dj-techniques-theory/
12. https://djtechtools.com/amp/2016/04/04/3-techniques-pioneer-djm-900nxs2s-eq-effects/
13. https://forum.djtechtools.com/t/rapid-fire-song-mixing-vs-start-to-finish-mixing/69958
14. https://forum.djtechtools.com/t/how-to-dj-without-too-many-breakdowns/77284
15. https://mixedinkey.com/book/control-the-energy-level-of-your-dj-sets/
16. https://wearecrossfader.co.uk/blog/how-to-mix-edm/
17. https://wearecrossfader.co.uk/blog/vinyl-brake-tricks-did-you-know/
18. https://wearecrossfader.co.uk/blog/how-pro-djs-mix-house-tech-how-its-done/
19. https://wearecrossfader.co.uk/blog/mix-like-a-techno-dj-3-ways-to-mix-techno/
20. https://wearecrossfader.co.uk/blog/3-dj-mixing-tutorials/
21. https://www.mixgraph.io/learn/dj-transition-techniques
22. https://www.mixgraph.io/glossary/drop-swap
23. https://www.mixgraph.io/glossary/echo-out
24. https://www.mixgraph.io/glossary/brake
25. https://www.musicianwave.com/what-is-a-double-drop/
26. https://dj.studio/blog/dj-tempo-change-techniques
27. https://dj.studio/blog/bad-dj-mixing-mistakes
28. https://djcoursesonline.com/dj-blog/2018/7/9/getting-dj-effects-to-work
29. https://djcoursesonline.com/dj-blog/2021/8/2/3-common-mixing-mistakes
30. https://homedjstudio.com/dj-loops/
31. https://news.djcity.com/how-to-improve-your-echo-out-transitions/ (Jazzy Jeff quotes)

#### Seen in search results only (fetch blocked or not attempted)
- Serato support limiter article, djay headroom help, homedjstudio gain structure, Thomann 5 transitions (429), Pioneer DJ DDJ-400 tutorials page, r/Beatmatch "DJing rule of thumbs" (mirror 404), r/DJs "mistakes during DJ set" (mirror refused), dnbforum double dropping (403), Crossfader "mix any genre", mixgraph loop-roll/reverb glossary, violetrecording mistakes, DJTT forum threads (effects, phrase matching, 140→128), Roland set-crafting article, Digital DJ Tips 6 mistakes / backup plan / Serato load-on-playing-deck, Engine DJ community reverb thread, elephorm Rekordbox FX course, Mixed In Key acapella post.

#### Distinct credible sources per topic (fetched only, counted by distinct page; distinct publishers in parentheses)
- **Topic A (transitions):** 26 pages (11 publishers: Digital DJ Tips, Digital DJ Pool, DJ TechTools + forum, Mixed In Key, Crossfader, mixgraph, Musician Wave, DJ.Studio, DJ Courses Online, Home DJ Studio, DJcity). Every sub-transition has >= 3 sources except double drop (1 fetched + 2 snippet) and power-down (2: mixgraph brake, DDJT trainwreck).
- **Topic B (mistakes):** 17 pages (9 publishers: Digital DJ Tips, Digital DJ Pool, DJ TechTools + forum, Mixed In Key, Crossfader, mixgraph, Musician Wave, DJ.Studio, DJ Courses Online), plus ~12 search-snippet-only supports (Serato, djay, Reddit, Roland, etc.).

Caveat on credibility: Crossfader, Digital DJ Tips and DJ.Studio are course/product vendors; mixgraph explicitly labels its numbers as conventions, not measurements. Reddit content could not be fetched directly (mirrors failed), so r/DJs and r/Beatmatch input is snippet-level only.

### Set building

Fetched and read:
1. Digital DJ Tips, "10 Secrets To Opening For Big Name DJs": https://www.digitaldjtips.com/how-to-warm-up-for-big-name-djs/
2. Digital DJ Tips, "5 Essential Tips for Playing A Great Warm-Up Set": https://www.digitaldjtips.com/5-essential-tips-for-playing-a-great-warm-up-set/
3. Digital DJ Tips, "How To Read A Crowd": https://www.digitaldjtips.com/how-to-read-a-crowd-and-what-happens-if-you-dont/
4. Digital DJ Tips, "How To Survive An 8-Hour DJ Set": https://www.digitaldjtips.com/how-to-survive-an-8-hour-dj-set/
5. Digital DJ Tips, "How To Handle Requests When DJing": https://www.digitaldjtips.com/how-to-handle-requests-when-djing/
6. Digital DJ Tips, "How to pack the perfect DJ set": https://www.digitaldjtips.com/rock-the-dancefloor/how-to-pack-the-perfect-dj-set/
7. Digital DJ Tips, Ferry Corsten on choosing tracks: https://www.digitaldjtips.com/how-to-choose-tracks-ferry-corsten/
8. Dubspot, "Opening DJ Tips": https://blog.dubspot.com/tips-for-opening-djs-josh-wink-hector-romero-mike-huckaby-dj-dan-shiftee
9. Mixed In Key, "Use Energy Level Detection": https://mixedinkey.com/workflows/use-energy-level-detection/
10. Mixed In Key book, "Control the energy level of your DJ sets": https://mixedinkey.com/book/control-the-energy-level-of-your-dj-sets/
11. DJ TechTools, "Reading the dance floor": https://djtechtools.com/2018/01/08/reading-dance-floor-important-dj-skill/
12. DJ TechTools forum, "Length of each song for a set?": https://forum.djtechtools.com/t/length-of-each-song-for-a-set/28560
13. DJ TechTools forum, "At a club: how much of a song do you typically play?": https://forum.djtechtools.com/t/at-a-club-how-much-of-a-song-do-you-typically-play/21548
14. DJ TechTools forum, "6hr Set: Need Advice": https://forum.djtechtools.com/t/6hr-set-need-advice/34481
15. UNVRS, "The Art of The Warm-Up: AJ Christou interview": https://www.unvrs.com/updates/the-art-of-the-warm-up-aj-christou-interview
16. 909originals, "Why one hour DJ sets just don't cut it": https://909originals.com/2019/12/04/time-for-a-new-industry-standard-why-one-hour-dj-sets-just-dont-cut-it/
17. Thomann, "Reading the audience as a DJ": https://www.thomannmusic.com/blog/learn/reading-the-audience-as-a-dj-understand-the-crowd/
18. We Are Crossfader, "How to Read a Crowd as a DJ": https://wearecrossfader.co.uk/blog/how-to-read-a-crowd-as-a-dj/
19. Crossfadr, Digweed/Tenaglia festival piece: https://crossfadr.com/?p=1716

Seen only in search-result snippets (lower confidence):
20. Red Bull, "How to play warm-up DJ sets" (Shy One, Anna Wall, Mantra quotes): https://www.redbull.com/us-en/how-to-play-warm-up-dj-sets-guide
21. Digital DJ Tips, "7 Secrets For Picking A Killer Last Track": https://digitaldjtips.com/?p=12132
22. Digital DJ Tips, "Prepare Crate": https://www.digitaldjtips.com/how-using-the-prepare-crate-makes-your-dj-sets-better/
23. Pro Mobile, "Slowing It Down": https://promobile.org.uk/issues/articles/183/Slowing-It-Down
24. mixgraph.io set planning guide (vendor): https://www.mixgraph.io/learn/dj-set-planning-guide

**Count:** 19 URLs fetched and read, plus 5 seen only in search snippets. That is **24 URLs from 12 distinct publishers**:
- Digital DJ Tips
- Dubspot
- Mixed In Key
- DJ TechTools (articles and forum)
- UNVRS
- 909originals
- Thomann
- We Are Crossfader
- Crossfadr
- Red Bull
- Pro Mobile
- mixgraph

**Not found:** no Resident Advisor, Mixmag or DJ Mag page came up for these topics, and Reddit (r/DJs, r/Beatmatch) threads could not be retrieved. No Pioneer DJ, Rekordbox or Serato page covered set-building rules.

### James Hype and David Guetta

#### James Hype (credible, distinct)
1. Hï Ibiza "Road To Now" interview: https://www.hiibiza.com/news/the-james-hype-hi-ibiza-interview [fetched]
2. FAZE Magazine, SYNC, Skills and the new CDJ-3000X: https://www.fazemag.de/james-hype-sync-skills-and-the-new-cdj-3000x/ [fetched]
3. Headliner, Wirral to Tomorrowland: https://www.headlinerhub.com/james-hype-wirral-tomorrowland.html [fetched]
4. Beatportal, pre-recorded sets through James Hype's perspective: https://www.beatportal.com/articles/686704-the-rise-of-pre-recorded-sets-a-look-through-james-hypes-perspective [fetched]
5. EDM House Network, Groove Cruise 2025 interview: https://edmhousenetwork.com/groovin-on-deck-james-hype-on-the-path-to-dj-greatness-classic-rock-music-spicy-margaritas-more-onboard-groove-cruise-2025/ [fetched]
6. Digital DJ Tips, Top 10 James Hype Moments: https://www.digitaldjtips.com/our-top-10-james-hype-moments-insane-dj-tricks-backstage-reveals/ [fetched]
7. MusicTech, 16-deck rig: https://musictech.com/news/music/james-hype-16-deck-dj-set-up-rig/ [fetched]
8. MusicTech, track in 20 minutes in Ableton Live 12: https://musictech.com/news/music/james-hype-make-new-track-20-minutes-ableton-live [fetched]
9. MusicRadar, Lil Uzi Vert edit / kick-drum quote: https://www.musicradar.com/news/watch-james-hype-lil-uzi-vert-edit [fetched, headline only]
10. Crossfader, 5 Lessons from James Hype: https://wearecrossfader.co.uk/blog/5-lessons-james-hype/ [fetched]
11. DJ Mag, How I DJ: James Hype: https://djmag.com/content/james-hype-how-i-dj [search-snippet]
12. DJ Mag, 16-deck setup teaser: https://djmag.com/news/james-hype-teases-new-16-deck-dj-setup [search-snippet]
13. Reddit r/electronicmusic, James Hype AMA (Sept 2024), thread 1fef9e2 [search-snippet]
14. Digital DJ Tips, James Hype's Mixing Skills course page: https://1.digitaldjtips.com/hype-sale [search-snippet]
15. Masterclass syllabus page (host brand unverified): bol-159001-d392-ca01-0001-prod.v.bitsof.love/exclusive-masterclasses/james-hype [search-snippet, uncertain]

**Count: 15 distinct sources (10 fetched, 5 search-snippet only).**

#### David Guetta (credible, distinct)
1. Yahoo / BANG Showbiz (Daily Star Wired column): https://sg.news.yahoo.com/david-guetta-never-fakes-performing-100000402.html [fetched]
2. MusicTech, "I've never played a pre-recorded set": https://musictech.com/news/industry/david-guetta-deadmau5-pre-recorded-dj-sets [fetched]
3. MusicTech, DJ mistakes / social media (WIRED): https://musictech.com/news/music/david-guetta-dj-mistake-social-media/ [fetched]
4. NME (Vibe interview), "I don't just show up and press play": https://www.nme.com/?p=1265064 [fetched]
5. DJ Times 2015, Listen Up: https://www.djtimes.com/2015/03/listen-up-david-guetta-edms-top-superstar-dj/ [fetched]
6. Sonic State, On Making A Remix: https://sonicstate.com/news/2021/07/14/david-guetta-on-making-a-remix [fetched]
7. Sonic State, WIRED DJ Tech Support chapters: https://sonicstate.com/news/2025/07/14/dj-tech-support-david-guetta [fetched]
8. Music Feeds, Coachella USB / Rekordbox: https://musicfeeds.com.au/?p=120667 [fetched]
9. Dancing Astronaut, Guetta & MORTEN New Rave Q&A: https://dancingastronaut.com/2020/07/david-guetta-and-morten-are-throwing-a-new-rave-qa/ [fetched]
10. Rolling Stone Australia profile: https://au.rollingstone.com/?p=90305 [fetched]
11. Ibiza Spotlight, Ushuaïa 2019 opening review: https://www.ibiza-spotlight.com/magazine/2019/06/it-was-big-opening-night-david-guetta-ushuaia [fetched]
12. DJ Mag, Inside Guetta's Top 100 DJs Winner's Set: https://djmag.com/features/inside-david-guettas-incredible-top-100-djs-winners-set [search-snippet]
13. DJ Mag, How I DJ: David Guetta: https://djmag.com/content/david-guetta-how-i-dj [search-snippet]
14. DJ Mag, Future rave Titanium edit: https://djmag.com/news/david-guetta-create-future-rave-titanium-edit-scratch [search-snippet]
15. DJ Mag Top 100 2019 profile: https://djmag.com/top100djs/2019/3/David-Guetta [search-snippet]
16. Rolling Stone, EDC: https://www.rollingstone.com/music/music-news/david-guetta-swedish-house-mafia-storm-electric-daisy-carnival-67147/ [search-snippet]
17. Rockol, Midem interview: https://www.rockol.it/news-201799/midem-parla-david-guetta [search-snippet]
- Excluded from the count (uncertain fan claim): Magnetic Mag 2012.

**Count: 17 distinct sources (11 fetched, 6 search-snippet only).**
