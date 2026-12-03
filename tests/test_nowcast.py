from datetime import datetime

from fastapi.testclient import TestClient

from ml.live_nowcast import HistoricalReplay
from ml.main import app

client = TestClient(app)


def test_nowcasting_catalogues_and_event_lookup():
    summary_resp = client.get('/api/nowcasting/summary')
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary['counts']['master'] == 16
    assert summary['counts']['solexs'] == 3
    assert summary['counts']['helios'] == 13
    assert summary['counts']['both'] == 0

    for route in ('/api/nowcasting/solexs', '/api/nowcasting/helios', '/api/nowcasting/master'):
        resp = client.get(route)
        assert resp.status_code == 200
        assert len(resp.json()['data']) > 0

    helios_filtered = client.get('/api/nowcasting/master?source=helios')
    assert helios_filtered.status_code == 200
    assert all(ev['detection_source'] == 'HEL1OS' for ev in helios_filtered.json()['data'])

    first_id = helios_filtered.json()['data'][0]['master_event_id']
    event_resp = client.get(f'/api/nowcasting/event/{first_id}')
    assert event_resp.status_code == 200
    assert event_resp.json()['event']['master_event_id'] == first_id


def test_nowcast_replay_endpoints_and_flare_demo_jump():
    reset_resp = client.post('/api/nowcast/replay/reset?start_index=0')
    assert reset_resp.status_code == 200
    assert reset_resp.json()['master']['state'] == 'NORMAL'
    assert reset_resp.json()['replay']['cursor'] == 0

    live_resp = client.get('/api/nowcast/live')
    assert live_resp.status_code == 200
    assert live_resp.json()['source_mode'] == 'REAL_ADITYA_L1_HISTORICAL_REPLAY'

    status_resp = client.get('/api/nowcast/status')
    assert status_resp.status_code == 200
    assert status_resp.json()['live_aditya_feed'] is False

    # Jump to real 2026-07-30 flare sequence and advance to exact trigger at 16:36:54
    jump_resp = client.post('/api/nowcast/replay/reset?start_index=15629')
    assert jump_resp.status_code == 200
    adv_resp = client.post('/api/nowcast/replay/advance?steps=985')
    assert adv_resp.status_code == 200
    adv = adv_resp.json()
    assert adv['helios']['state'] == 'NOWCAST TRIGGERED'
    assert adv['helios']['active_event'] is not None
    assert 'final_peak' not in adv['helios']['active_event']

    # Advance through recovery to ENDED
    rec_resp = client.post('/api/nowcast/replay/advance?steps=740')
    assert rec_resp.status_code == 200
    events_resp = client.get('/api/nowcast/events')
    assert events_resp.status_code == 200
    assert len(events_resp.json()['helios']['completed']) >= 1

    # Reset cleanly so replay cursor starts fresh
    client.post('/api/nowcast/replay/reset?start_index=0')


def test_causal_replay_invariants():
    """Verify sequential causality invariants from ml/validate_live_nowcast.py."""
    replay = HistoricalReplay()
    initial = replay.status()
    assert initial['replay']['cursor'] == 0
    assert initial['master']['state'] == 'NORMAL'

    replay.reset(15629)
    first_trigger = None
    trigger_snapshot = None
    for _ in range(1800):
        before = replay.cursor
        snapshot = replay.advance(steps=1)
        assert replay.cursor == before + 1
        event = snapshot['helios']['active_event'] or snapshot['solexs']['active_event']
        if event and first_trigger is None:
            first_trigger = event['trigger_time']
            trigger_snapshot = event.copy()

    final_snapshot = replay.status()
    assert first_trigger is not None
    assert 'final_peak' not in trigger_snapshot
    completed = final_snapshot['completed_events']['helios'] + final_snapshot['completed_events']['solexs']
    assert len(completed) >= 1
    final_event = completed[0]
    trigger_time = datetime.fromisoformat(str(first_trigger))
    peak_time = datetime.fromisoformat(str(final_event['final_peak_time']))
    assert peak_time >= trigger_time
