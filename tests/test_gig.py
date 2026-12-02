"""Tags, the gig file, the floor reading and tempo-zone blend lengths.

THREADING CONTEXT: main thread (pytest), no audio device. Synthetic crate
(tests/test_integration.make_analysis), as tests/test_set_planning.py does.
"""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from djai import cli, config, crowd, gig, planner, selector, transition
from djai.deck import SAMPLE_RATE, LoadedTrack
from djai.library_import import ImportedTrack, apply_import, write_playlists
from tests.test_integration import make_analysis

KEYS = [f"{n}{m}" for n in range(1, 13) for m in "AB"]


def _crate(tmp_path, n: int = 30, seed: int = 5, bpm=(120.0, 130.0)):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        p = tmp_path / f"g{i:02d}.wav"
        p.write_bytes(b"x")
        t = make_analysis(f"g{i:02d}", round(rng.uniform(*bpm), 1), rng.choice(KEYS),
                          round(rng.uniform(0.2, 0.8), 3), p)
        object.__setattr__(t, "title", f"Song {i:02d}")
        out.append(t)
    return out


# --- tags ---------------------------------------------------------------------


def test_tag_words_parse_set_and_clear():
    assert gig.parse_changes(["hit", "era=2000s", "block=Reggaeton", "rating=4"]) == {
        "hit": True, "era": "2000s", "block": "reggaeton", "rating": 4}
    assert gig.parse_changes(["-hit", "no-anthem", "clean"]) == {
        "hit": False, "anthem": False, "explicit": False}
    assert gig.parse_changes(["clear"])["rating"] == 0
    for bad in (["loud"], ["rating=9"], ["mood=happy"], ["rating=x"]):
        with pytest.raises(ValueError):
            gig.parse_changes(bad)


def test_tags_survive_a_round_trip_and_a_broken_file_is_no_tags(tmp_path):
    tags = {}
    gig.apply_changes(tags, "a", {"hit": True, "block": "house"})
    gig.apply_changes(tags, "b", {})          # empty: not written
    gig.save_tags(tmp_path, tags)
    back = gig.load_tags(tmp_path)
    assert back == {"a": gig.Tags(hit=True, block="house")}
    gig.tags_path(tmp_path).write_text("{not json", encoding="utf-8")
    assert gig.load_tags(tmp_path) == {}


def test_an_import_never_overwrites_a_hand_tag():
    tags = {}
    gig.apply_changes(tags, "a", {"block": "reggaeton"})
    kept = gig.apply_changes(tags, "a", {"block": "pop"}, source="rekordbox")
    assert kept.block == "reggaeton" and kept.source == "hand"
    fresh = gig.apply_changes(tags, "b", {"block": "pop"}, source="rekordbox")
    assert fresh.block == "pop" and fresh.source == "rekordbox"


def test_rekordbox_fields_become_tags_and_junk_genres_do_not():
    assert gig.rekordbox_changes("Tech House", "2004", "204") == {
        "block": "tech house", "era": "2000s", "rating": 4}
    assert gig.rekordbox_changes("Music", "", "0") == {}


def test_familiarity_from_hit_anthem_or_rating():
    assert gig.Tags(hit=True).familiarity == 1.0
    assert gig.Tags(anthem=True).familiarity == 1.0
    assert gig.Tags(rating=5).familiarity == pytest.approx(gig.RATING_FAMILIARITY)
    assert gig.Tags().familiarity == 0.0


def test_a_rekordbox_import_seeds_tags(tmp_path, monkeypatch):
    track = _crate(tmp_path, n=1)[0]
    monkeypatch.setattr("djai.analysis.track_hash", lambda p: track.track_id)
    monkeypatch.setattr("djai.analysis.load_cached", lambda tid, d: track)
    monkeypatch.setattr("djai.analysis.write_sidecar", lambda ta, d: None)
    imp = ImportedTrack(path=__import__("pathlib").Path(track.path), title="Song 00",
                        tags=gig.rekordbox_changes("Afro House", "2019", "153"))
    [summary] = apply_import([imp], tmp_path, analyze_missing=False)
    assert summary.status == "updated", summary.notes
    assert gig.load_tags(tmp_path)[track.track_id] == gig.Tags(
        era="2010s", block="afro house", rating=3, source="rekordbox")


# --- the gig file -------------------------------------------------------------


def _write(tmp_path, body) -> str:
    p = tmp_path / "gig.json"
    p.write_text(json.dumps(body), encoding="utf-8")
    return str(p)


def test_a_gig_scopes_the_crate_and_names_what_it_could_not_find(tmp_path):
    crate = _crate(tmp_path)
    g = gig.load_gig(_write(tmp_path, {
        "crate": ["Song 01", "Song 02", "Song 03"], "must_play": ["Song 07"],
        "do_not_play": ["Song 02"], "clean": True, "name": "Fri"}), crate, tmp_path)
    assert g.name == "Fri" and g.clean
    # A must-play joins the crate; do-not-play always wins.
    assert {"g01", "g02", "g03", "g07"} == set(g.crate_ids)
    excluded = g.excluded(crate, {})
    pool = {t.track_id for t in crate} - excluded
    assert pool == {"g01", "g03", "g07"}
    bad = gig.load_gig(_write(tmp_path, {"must_play": ["Nothing Like This"]}), crate, tmp_path)
    assert bad.unresolved == ["must-play 'Nothing Like This' matches no track"]


def test_a_clean_night_drops_explicit_tracks_but_not_a_named_must_play(tmp_path):
    crate = _crate(tmp_path, n=5)
    tags = {"g01": gig.Tags(explicit=True), "g02": gig.Tags(explicit=True)}
    g = gig.load_gig(_write(tmp_path, {"clean": True, "must_play": ["Song 02"]}),
                     crate, tmp_path)
    assert g.excluded(crate, tags) == {"g01"}
    assert g.objection(crate[1], tags) == "tagged explicit, and tonight is clean"
    assert g.objection(crate[2], tags) == ""


def test_a_gig_crate_can_be_an_imported_playlist(tmp_path):
    crate = _crate(tmp_path, n=6)
    write_playlists({"Friday": ["g00", "g04"]}, tmp_path)
    g = gig.load_gig(_write(tmp_path, {"playlist": "Friday"}), crate, tmp_path)
    assert set(g.crate_ids) == {"g00", "g04"}
    missing = gig.load_gig(_write(tmp_path, {"playlist": "Saturday"}), crate, tmp_path)
    assert "playlist 'Saturday' is not imported (have: Friday)" in missing.unresolved


def test_a_broken_gig_file_says_what_is_wrong(tmp_path):
    crate = _crate(tmp_path, n=3)
    for body, words in (({"must_play": ["Song 01"], "do_not_play": ["Song 01"]},
                         "both must-play and do-not-play"),
                        ({"mustplay": []}, r"unknown key\(s\) mustplay")):
        with pytest.raises(ValueError, match=words):
            gig.load_gig(_write(tmp_path, body), crate, tmp_path)
    (tmp_path / "gig.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        gig.load_gig(str(tmp_path / "gig.json"), crate, tmp_path)


# --- scoring ------------------------------------------------------------------


def _two(tmp_path):
    crate = _crate(tmp_path, n=2)
    return crate[0], crate[1]


def test_anthems_wait_for_the_peak_and_familiar_songs_scale_with_the_floor(tmp_path):
    cur, cand = _two(tmp_path)
    ctx = {"tags": {cand.track_id: gig.Tags(anthem=True)}}
    before, _, pen = gig.score(cand, cur, ctx, peak=False)
    at, terms, _ = gig.score(cand, cur, ctx, peak=True)
    assert pen == ["anthem held for the peak"]
    assert at - before == pytest.approx(2 * gig.W_ANTHEM)
    hit = {"tags": {cand.track_id: gig.Tags(hit=True)}}
    one = gig.score(cand, cur, hit, peak=False)[0]
    three = gig.score(cand, cur, dict(hit, familiar=3.0), peak=False)[0]
    assert three == pytest.approx(3 * one) and one == pytest.approx(gig.W_FAMILIAR)


def test_a_block_and_an_era_carry_on_and_must_plays_grow_more_urgent(tmp_path):
    cur, cand = _two(tmp_path)
    same = gig.Tags(block="reggaeton", era="2000s")
    ctx = {"tags": {cur.track_id: same, cand.track_id: same}}
    s, terms, _ = gig.score(cand, cur, ctx, peak=False)
    assert terms == {"block": gig.W_BLOCK, "era": gig.W_ERA}
    assert gig.score(cand, cur, dict(ctx, block=0.0), peak=False)[1]["block"] == 0.0
    must = {"tags": {}, "must": {cand.track_id}}
    early = gig.score(cand, cur, dict(must, urgency=0.0), peak=False)[0]
    late = gig.score(cand, cur, dict(must, urgency=1.0), peak=False)[0]
    assert (early, late) == (gig.W_MUST, 2 * gig.W_MUST)


def test_the_selector_takes_the_tags_without_overriding_the_tiers(tmp_path):
    crate = _crate(tmp_path)
    cur = crate[0]
    plain = selector.rank_candidates(crate, cur, set())
    last = plain[-1]
    ctx = {"tags": {last.track.track_id: gig.Tags(hit=True, anthem=True)},
           "must": {last.track.track_id}, "urgency": 1.0, "peak": True}
    tagged = selector.rank_candidates(crate, cur, set(), gig=ctx)
    moved = next(c for c in tagged if c.track.track_id == last.track.track_id)
    assert moved.terms["anthem"] == gig.W_ANTHEM and "must_play" in moved.terms
    # Within its tier it climbs; a better tier still comes first.
    assert [c.tier for c in tagged] == sorted(c.tier for c in tagged)
    same_tier = [c for c in tagged if c.tier == moved.tier]
    assert same_tier[0].track.track_id == moved.track.track_id


def test_peak_is_read_from_the_phase_when_the_context_does_not_say(tmp_path):
    crate = _crate(tmp_path, n=8)
    cand = crate[3]
    ctx = {"tags": {cand.track_id: gig.Tags(anthem=True)}}
    peak = selector.rank_candidates(crate, crate[0], set(), set_phase="peak", gig=ctx)
    warm = selector.rank_candidates(crate, crate[0], set(), set_phase="warmup", gig=ctx)
    pick = lambda r: next(c for c in r if c.track.track_id == cand.track_id)
    assert "anthem" in pick(peak).terms
    assert "anthem held for the peak" in pick(warm).penalties


def test_the_planner_plays_the_must_plays_and_holds_anthems_for_its_peak(tmp_path):
    crate = _crate(tmp_path, n=30)
    must = {crate[5].track_id, crate[9].track_id}
    anthem = crate[12].track_id
    ctx = {"tags": {anthem: gig.Tags(anthem=True)}, "must": must, "urgency": 0.0}
    plan = planner.plan_set(crate, crate[0], [], [], planner.PERSONAS["default"],
                            minutes=60.0, gig=ctx)
    ids = [s.track.track_id for s in plan.slots]
    assert must <= set(ids)
    if anthem in ids:
        slot = plan.slots[ids.index(anthem)]
        assert slot.target >= gig.PEAK_TARGET - 1e-9


# --- crowd --------------------------------------------------------------------


def test_floor_words_read_as_readings():
    assert crowd.parse("full") == "full" and crowd.parse("packed") == "full"
    assert crowd.parse("floor is dying") == "thinning"
    assert crowd.parse("dead") == "empty"
    assert crowd.parse("clear") == ""
    assert crowd.parse("purple") is None
    assert crowd.effect("empty").recue and crowd.effect("empty").block == 0.0
    assert crowd.effect("thinning").familiar == 2.0 and crowd.effect("").energy == 0.0


# --- tempo zones --------------------------------------------------------------


def test_tempo_zones_cap_slow_sets_and_leave_fast_ones_alone():
    zones = transition.parse_zones("118:16, 100:8, junk, 0:4")
    assert zones == ((100.0, 8.0), (118.0, 16.0))
    assert [transition.zone_max_bars(b, zones) for b in (90.0, 100.0, 117.9, 128.0, 0.0)] == [
        8.0, 16.0, 16.0, None, None]
    assert transition.zone_max_bars(90.0, ()) is None


@pytest.mark.parametrize("bpm", [90.0, 110.0])
def test_a_slow_set_generates_short_blends(started, monkeypatch, bpm):
    s = started
    monkeypatch.setattr(s, "_playing_bpm", lambda: bpm)
    cap = transition.zone_max_bars(bpm)
    choice = transition.TransitionChoice(style="bass_swap", rule="test", entry="mix_in",
                                         hot_cue_index=None)
    capped = 0
    for i in range(6):
        s.shape_history = [f"x{i}/{k}" for k in range(i)]
        params, source, note = s._generated_or(transition.preset_params("bass_swap"), choice,
                                               s.crate[3 + i], 0.0, "test")
        if "relaxed" in note:
            continue
        capped += 1
        assert float(params.length_bars) <= cap, (params.name, params.length_bars, note)
        assert f"at most {cap:.0f} bars" in note
    assert capped >= 4


def test_a_fast_set_is_not_capped_and_an_impossible_cap_relaxes(started, monkeypatch):
    s = started
    choice = transition.TransitionChoice(style="bass_swap", rule="test", entry="mix_in",
                                         hot_cue_index=None)
    monkeypatch.setattr(s, "_playing_bpm", lambda: 128.0)
    _params, _source, note = s._generated_or(transition.preset_params("bass_swap"), choice,
                                             s.crate[3], 0.0, "test")
    assert "tempo zone" not in note
    # A zone no generated shape can meet: the uncapped choice plays and says so.
    monkeypatch.setattr(transition, "TEMPO_ZONES", ((200.0, 1.0),))
    params, _source, note = s._generated_or(transition.preset_params("bass_swap"), choice,
                                            s.crate[3], 0.0, "test")
    assert "tempo zone cap 1 bars relaxed" in note and params.length_bars > 1.0


# --- the session --------------------------------------------------------------


TONE = (0.1 * np.sin(2 * np.pi * 110.0 * np.arange(int(240 * SAMPLE_RATE)) / SAMPLE_RATE)
        ).astype(np.float32)
TONE = np.stack([TONE, TONE], axis=1)


@pytest.fixture
def session(tmp_path, monkeypatch):
    crate = _crate(tmp_path)
    monkeypatch.setattr(cli, "load_track", lambda a: LoadedTrack(analysis=a, audio=TONE))
    monkeypatch.setattr(config, "TIME_STRETCH_ENABLED", False)
    s = cli.Session(crate, log_dir=tmp_path / "logs", cache_dir=tmp_path / "cache")
    s.attach_set_state(tmp_path / "state.json")
    yield s
    s.shutdown()


@pytest.fixture
def started(session):
    assert session.start_first_track()
    return session


def _events(s, name):
    lines = s.session_log.path.read_text().splitlines()
    return [e for e in map(json.loads, lines) if e["event"] == name]


def test_the_autopilot_only_chooses_from_tonights_crate(session, tmp_path):
    reply = cli.handle_override(session, "gig load " + _write(tmp_path, {
        "crate": ["Song 03", "Song 04", "Song 05", "Song 06"], "do_not_play": ["Song 05"]}))
    assert "4 of 30 tracks" in reply
    assert session.start_first_track()
    for _ in range(2):
        session._cued = None
        assert session.cue_next(origin="test")
    chosen = [t.track_id for t in session.history]
    assert len(chosen) == 3 and set(chosen) == {"g03", "g04", "g06"}
    assert _events(session, "gig")[0]["crate"] == 4


def test_a_request_outside_the_gig_still_plays_with_a_warning(session):
    cli.handle_override(session, "gig never Song 07")
    assert session.start_first_track()
    reply = cli.handle_override(session, "cue Song 07")
    assert "Queued Song 07" in reply and "do-not-play" in reply


def test_must_and_allow_edit_the_gig_at_the_prompt(session):
    assert "must play tonight" in cli.handle_override(session, "gig must Song 08")
    assert session.gig.must == ("g08",)
    assert "back to normal" in cli.handle_override(session, "gig allow Song 08")
    assert session.gig.must == ()
    assert "Gig cleared" in cli.handle_override(session, "gig off")
    assert session.gig is None


def test_tags_set_at_the_prompt_persist_and_reach_the_selector(session):
    reply = cli.handle_override(session, "tag Song 04 hit block=house rating=3")
    assert reply == "Song 04: hit block=house rating=3."
    assert gig.load_tags(session.cache_dir)["g04"].hit
    assert "1 tagged track(s)" in cli.handle_override(session, "tags")
    assert cli.handle_override(session, "tags Song 04") == "Song 04: hit block=house rating=3."
    assert "unknown tag" in cli.handle_override(session, "tag Song 04: loud")
    ctx = session._gig_ctx()
    assert ctx["tags"]["g04"].hit and ctx["familiar"] == 1.0


def test_a_colon_separates_a_title_that_ends_in_a_tag_word():
    assert cli._split_tag_request("hit the road: anthem") == ("hit the road", ["anthem"])
    assert cli._split_tag_request("Song 04 hit -explicit") == ("Song 04", ["hit", "-explicit"])


def test_the_floor_reading_steers_until_it_goes_stale(session, monkeypatch):
    reply = cli.handle_override(session, "floor thinning")
    assert reply.startswith("Floor thinning")
    ctx = session._gig_ctx()
    assert ctx["familiar"] == 2.0
    assert session.state_blob()["crowd"]["reading"] == "thinning"
    assert _events(session, "crowd")[0]["action"] == "thinning"
    monkeypatch.setattr(session, "played_minutes",
                        lambda: config.CROWD_FRESH_MINUTES + 0.1)
    assert session.crowd_reading() == ""
    assert session.state_blob()["crowd"] == {"reading": "", "minutes_left": 0.0}
    assert "Say `floor full`" in cli.handle_override(session, "floor purple")


def test_an_empty_floor_makes_the_set_bolder_and_leans_the_next_pick_up(session):
    before = session.aggression_nudge
    cli.handle_override(session, "floor empty")
    assert session.aggression_nudge > before
    seen = {}
    real = session._cue_candidate

    def spy(candidate, idle, energy_direction, origin, note):
        seen["energy"] = energy_direction
        return real(candidate, idle, energy_direction, origin, note)

    session._cue_candidate = spy
    assert session.start_first_track()
    session._cued = None
    session.set_plan = None
    assert session.cue_next(origin="test")
    assert seen["energy"] == crowd.effect("empty").energy
