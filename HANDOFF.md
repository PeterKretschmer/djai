# dj-ai handoff

Written 2026-12-24. The last code change was on 2026-12-22.

## What this is

A local AI DJ for Windows. It plans a set from analysed tracks, mixes it live,
and takes requests by chat. A local model (`llama3.1:8b` through Ollama) designs
blends and answers chat. The web "booth" screen is in `static/`.

Read first: `CLAUDE.md` (rules, mostly UI), `ARCHITECTURE.md` (module map), and
D42-D51 at the end of `DECISIONS.md` (recent work, with measurements).

## Where things stand

| Repo | Branch | Commit | State |
|---|---|---|---|
| `dj-ai` (work here) | `djai-perform` | `1b3a13d` (last code change) | Committed, only on this computer |
| `../djai-github` (public copy) | `main` | `f9f3e57` | Pushed to github.com/PeterKretschmer/djai |

- Full test suite on 2026-12-22: 2,003 passed, no failures.
- **Not yet proven:** none of the latest changes has been through a long live
  set, and nobody has listened to blends made by the new search.

## What changed in the last session

| Change | Decision |
|---|---|
| Sound comes back by itself after the audio stream dies | D45 |
| The model reloads in the background if Ollama drops it mid-set | D46 |
| The first plan follows the opening track's tempo and key | D47 |
| Ollama is reached at `127.0.0.1`; `localhost` cost 2 s per new connection | D48 |
| The model no longer revises blends (`PREVIEW_LLM_REVISION=0`) | D49 |
| The blend search avoids making two singers overlap for longer | D50 |
| The blend search judges a longer blend by its own ending, and by volume dips | D51 |

The outdated stems test was fixed too. A Claude fallback for Ollama was added
and then removed at the user's request: do not bring it back.

## Next steps

1. **The user plays a real set** of 20 minutes or more, with Roblox closed (it
   competes for the graphics card), and turns the headphones off and on once.
   A real unplug has never been tested, only simulated.
2. **Read that set's log**, the newest large `logs/session_*.jsonl`. Tests and
   scripts write small logs there too. Look for:
   - `preview` events: status, `elapsed_ms`, how often changes were kept
   - `model` lines: the model going away and coming back
   - `stream_stalled`, `stream_resumed`, `audio_stream`, `fallback_engaged` and
     `fallback_released`: every engaged should have a released after it
   - chat reply times (about 0.7-1.2 s expected)
3. **Fix what the log or the user's ears show.** Do not keep tuning the blend
   score: the remaining gains are small, and it has not been checked by ear.

Later, if wanted:

- Listening checks only the user can do: `eval/scorecard_final.md` (blank), and
  the A/B pairs in `renders/ab/ai_revision_2026-12-22/` (`key.txt` has the
  answers). Those pairs compare the model's changes, not D50 or D51.
- Before-and-after pairs for D50 and D51. Offered; the user said "not now".
- Split up `djai/cli.py` (10,616 lines). No audible benefit, so after a good set.

## Traps

- **Counting improved blends:** a `preview` with status `budget` or `reverted`
  can still have kept a change from its first round. Compare the final
  parameters with the original, not the status.
- **The blend score favours the search**, because the search steers by it. Use
  designs it has not been tested on. The last gain (0.397 to 0.366, 15 better
  and 10 worse) was modest.
- **More time does not fix blend checks.** Run alone, 7 of 12 slow ones still
  ran out of the 8 s budget, and only 1 of the other 5 improved.
- **Line endings:** the repo is mostly LF, but some docs are mixed. If a small
  edit shows a whole-file diff, the endings changed.
- **Do not search the whole project folder** with `grep -r`: the caches are
  huge. Use `git grep`.
- **Unload the model after experiments** so it does not hold graphics memory.

## Running things

```powershell
py -3.12 -m djai preflight
```

```powershell
py -3.12 -m djai play --ui --autostart
```

**Tests:** run one `pytest` process per file, at most three at a time. In that
setup `test_phase3_stems.py` needs over 15 minutes and `test_phase2_audio.py`
about 11, so allow for that or split them. Some test names contain spaces.

**Syncing to `djai-github`:** commit here, then copy the changed files across.
First check that they matched before the change. Leave out `DECISIONS.md` and
keep that repo's own `.gitignore`. When a default changes, update its
`.env.example`. Run the closest tests there before committing.

## Working with this user

- Explain in plain language, short, with the result first.
- Measure before changing, and correct wrong numbers openly.
- Commit or push only when asked. Commit and push are separate requests.
- Update this file when a task finishes, well before the chat gets long, and
  suggest a new chat then. Keep it short and edit it in place.
- Use the gstack `/browse` skill for web browsing, never the
  `mcp__claude-in-chrome__*` tools (from the user's global instructions).
- Record decisions in `DECISIONS.md` as the next D-number (D52), with a
  `Reverse:` line.

## Leave alone

Untracked and there before this work: `Claude outputs/`, `JOINT_PLAN.md` (a plan
shared with another AI, written 2026-12-10, so partly out of date),
`cache_backup_pre_sections_2026-12-01/` and `djai.egg-info/`.
