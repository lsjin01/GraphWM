"""Temporal and multi-view verification for projection-sensitive relations."""

from __future__ import annotations


RelationKey = tuple[str, str, str]


class RelationConsensusTracker:
    """Promote relation candidates only after sufficient independent evidence."""

    def __init__(
        self,
        minimum_temporal_support: int = 3,
        minimum_camera_support: int = 2,
        maximum_missing_frames: int = 1,
    ) -> None:
        self.minimum_temporal_support = minimum_temporal_support
        self.minimum_camera_support = minimum_camera_support
        self.maximum_missing_frames = maximum_missing_frames
        self._state: dict[RelationKey, dict] = {}

    def update(
        self,
        candidates: dict[RelationKey, set[str]],
        visible_entities: set[str] | None = None,
    ) -> tuple[list[dict], list[dict]]:
        """Return candidates and verified relations with occlusion-aware memory.

        When visibility is supplied, a missing relation is negative evidence only
        if both endpoints are observable. If either endpoint is outside the
        current observation, the last verified relation remains in memory.
        """
        for key, state in self._state.items():
            if key not in candidates:
                state["consecutive_support"] = 0
                observable = (
                    visible_entities is None
                    or (key[0] in visible_entities and key[2] in visible_entities)
                )
                if observable:
                    state["missing_frames"] += 1
                    state["observation_status"] = "observed_absent"
                else:
                    state["unobserved_frames"] += 1
                    state["observation_status"] = "occluded_memory"

        candidate_records = []
        for key, cameras in sorted(candidates.items()):
            state = self._state.setdefault(key, {
                "consecutive_support": 0,
                "missing_frames": 0,
                "verified": False,
                "verification_source": None,
                "last_camera_support": [],
                "unobserved_frames": 0,
                "observation_status": "observed",
            })
            state["consecutive_support"] += 1
            state["missing_frames"] = 0
            state["unobserved_frames"] = 0
            state["observation_status"] = "observed"
            state["last_camera_support"] = sorted(cameras)
            if len(cameras) >= self.minimum_camera_support:
                state["verified"] = True
                state["verification_source"] = "multi_view"
            elif state["consecutive_support"] >= self.minimum_temporal_support:
                state["verified"] = True
                if state["verification_source"] != "multi_view":
                    state["verification_source"] = "temporal_single_view"
            candidate_records.append(self._record(key, state, verified=False))

        verified_records = []
        expired = []
        for key, state in sorted(self._state.items()):
            if (
                state["verified"]
                and state["missing_frames"] <= self.maximum_missing_frames
            ):
                verified_records.append(self._record(key, state, verified=True))
            elif state["missing_frames"] > self.maximum_missing_frames:
                expired.append(key)
        for key in expired:
            del self._state[key]
        return candidate_records, verified_records

    def _record(self, key: RelationKey, state: dict, verified: bool) -> dict:
        source, relation, target = key
        camera_count = len(state["last_camera_support"])
        temporal_support = state["consecutive_support"]
        if state["verification_source"] == "multi_view":
            confidence = min(.98, .85 + .04 * (camera_count - 2))
        else:
            confidence = min(.84, .45 + .1 * temporal_support)
        return {
            "source": source,
            "type": relation,
            "target": target,
            "camera_support": state["last_camera_support"],
            "camera_support_count": camera_count,
            "temporal_support": temporal_support,
            "verified": bool(verified and state["verified"]),
            "verification_source": state["verification_source"],
            "confidence": round(confidence, 4),
            "stale_frames": state["missing_frames"],
            "unobserved_frames": state.get("unobserved_frames", 0),
            "observation_status": state.get("observation_status", "observed"),
        }
