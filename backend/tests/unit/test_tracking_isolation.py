"""Unit tests for isolated ByteTrackTracker adapter and TrackingSession lifecycle."""

from __future__ import annotations

from backend.core.enums import Provider
from backend.detection.base import RawDetection
from backend.tracking.base import TrackedObservation
from backend.tracking.bytetrack_adapter import ByteTrackAdapter
from backend.tracking.session import TrackingSession


def _person(x1: float, conf: float = 0.9) -> RawDetection:
    return RawDetection(
        class_id=0,
        class_name="person",
        confidence=conf,
        bbox_xyxy=[x1, 20.0, x1 + 100.0, 220.0],
    )


def test_two_sessions_never_share_tracker_state_or_ids():
    s1 = TrackingSession(session_id="s1", camera_id="CAM-1", provider=Provider.LOCAL)
    s2 = TrackingSession(session_id="s2", camera_id="CAM-2", provider=Provider.LOCAL)

    # Confirm a track in s1 across 3 frames
    for seq, ts in [(1, 0.0), (2, 0.125), (3, 0.25)]:
        res1 = s1.process_frame([_person(10.0 + seq * 2)], frame_sequence=seq, frame_timestamp_seconds=ts)
        assert res1.status == "processed"

    # First confirmed track in s2 starts fresh from its own ByteTrackTracker instance
    assert s1._tracker is not s2._tracker
    for seq, ts in [(1, 0.0), (2, 0.125), (3, 0.25)]:
        res2 = s2.process_frame([_person(500.0 + seq * 2)], frame_sequence=seq, frame_timestamp_seconds=ts)
        assert res2.status == "processed"

    ids1 = {o.track_id for o in res1.observations if o.track_id is not None}
    ids2 = {o.track_id for o in res2.observations if o.track_id is not None}
    assert ids1 and ids2
    # Both independent sessions allocate their own track ID sequence starting at 0
    assert ids1 == {0}
    assert ids2 == {0}


def test_duplicate_and_out_of_order_sequences_are_rejected_without_calling_tracker():
    calls: list[float] = []

    class _SpyTracker:
        def update(self, detections, frame_timestamp_seconds: float):
            calls.append(frame_timestamp_seconds)
            return []

    session = TrackingSession(
        session_id="s_spy",
        camera_id="CAM-1",
        provider=Provider.LOCAL,
        tracker=_SpyTracker(),
    )

    r1 = session.process_frame([_person(10.0)], frame_sequence=1, frame_timestamp_seconds=1.0)
    assert r1.status == "processed"

    r_dup = session.process_frame([_person(10.0)], frame_sequence=1, frame_timestamp_seconds=1.1)
    assert r_dup.status == "dropped_out_of_order"

    r_old = session.process_frame([_person(10.0)], frame_sequence=0, frame_timestamp_seconds=1.2)
    assert r_old.status == "dropped_out_of_order"

    r_back_ts = session.process_frame([_person(10.0)], frame_sequence=2, frame_timestamp_seconds=0.5)
    assert r_back_ts.status == "dropped_out_of_order"

    # Only the valid frame ever reached tracker.update()
    assert calls == [1.0]
    assert session.dropped_frames == 3
    assert session.processed_frames == 1


def test_variable_frame_gaps_pass_exact_timestamp_to_tracker():
    seen_timestamps: list[float] = []

    class _TsTracker:
        def update(self, detections, frame_timestamp_seconds: float):
            seen_timestamps.append(frame_timestamp_seconds)
            return []

    session = TrackingSession(
        session_id="s_vfr",
        camera_id="CAM-1",
        provider=Provider.LOCAL,
        tracker=_TsTracker(),
    )
    for seq, ts in [(1, 0.0), (2, 0.05), (3, 0.8), (4, 2.35)]:
        res = session.process_frame([_person(20.0)], frame_sequence=seq, frame_timestamp_seconds=ts)
        assert res.status == "processed"

    assert seen_timestamps == [0.0, 0.05, 0.8, 2.35]


def test_bytetrack_adapter_maps_unconfirmed_minus_one_to_none_and_empty_input():
    adapter = ByteTrackAdapter(
        frame_rate=8.0,
        track_activation_threshold=0.25,
        minimum_consecutive_frames=1,
        high_conf_det_threshold=0.25,
    )
    first = adapter.update([_person(10.0)], frame_timestamp_seconds=0.0)
    assert len(first) == 1
    assert isinstance(first[0], TrackedObservation)
    assert first[0].class_name == "person"
    assert first[0].timestamp_seconds == 0.0
    # Unconfirmed tracker_id (-1) must be exposed as None
    assert first[0].track_id is None

    second = adapter.update([_person(14.0)], frame_timestamp_seconds=0.125)
    assert len(second) == 1
    assert second[0].track_id == 0

    empty = adapter.update([], frame_timestamp_seconds=0.25)
    assert empty == []


def test_closing_session_releases_tracker_and_rejects_further_frames():
    session = TrackingSession(session_id="s_close", camera_id="CAM-1", provider=Provider.LOCAL)
    assert session._tracker is not None

    session.close()
    assert session.state == "CLOSED"
    assert session._tracker is None

    res = session.process_frame([_person(10.0)], frame_sequence=1, frame_timestamp_seconds=0.0)
    assert res.status == "session_closed"


def test_idle_expiry_closes_session_and_releases_tracker():
    now = [1000.0]
    session = TrackingSession(
        session_id="s_idle",
        camera_id="CAM-1",
        provider=Provider.LOCAL,
        idle_timeout_s=300.0,
        clock=lambda: now[0],
    )
    assert session.is_expired() is False

    now[0] = 1299.0
    assert session.is_expired() is False

    now[0] = 1301.0
    assert session.is_expired() is True
    assert session.expire_if_idle() is True
    assert session.state == "CLOSED"
    assert session._tracker is None
