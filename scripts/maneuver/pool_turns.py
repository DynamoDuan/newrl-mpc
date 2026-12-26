"""Pool equal-sized G1JumpTurnFullSparse shards along the world axis."""
import json
from pathlib import Path
import sys

import torch
from newrl.algos.common.replay import ReplayBuffer


def pool(root: Path):
    angles = (90, 180, 270)
    shards = [ReplayBuffer.from_rollout(root / str(a) / "G1JumpTurnFullSparse.pt") for a in angles]
    worlds, steps = min(s.num_envs for s in shards), shards[0].filled
    for angle, shard in zip(angles, shards, strict=True):
        assert shard.filled == len(shard.checkpoint_rows) == steps
        for obs in (shard.storage["observation"], shard.storage["next", "observation"]):
            assert (obs["command"][..., 5].rad2deg() - angle).abs().max() < 1e-3
        assert not shard.storage["next", "done"][:-1].any()
        assert shard.storage["next", "terminated"][-1].all()
        rewards = shard.storage["next", "reward"]
        assert (rewards["task"][-1] > 0).all()
        assert (rewards["sparse_rotation"].sum(0) == 2).all()
    replay = ReplayBuffer(steps, worlds * len(angles), "cpu")
    for i in range(steps):
        row = torch.cat([s.storage[i, :worlds] for s in shards], 0)
        if i == 0:
            replay.build(row)
        replay.add_checkpoint(*(torch.cat([s.checkpoint_rows[i][k][:worlds] for s in shards], 0) for k in (0, 1)))
        replay.add(row)
    replay.save(root / "pooled.pt")
    loaded = ReplayBuffer.from_rollout(root / "pooled.pt")
    torch.testing.assert_close(loaded.storage, replay.storage)
    actions = loaded.storage["action"].transpose(0, 1).flatten(1)
    meta = dict(world_angle=[a for a in angles for _ in range(worlds)],
                unique_sequences=torch.unique(actions, dim=0).size(0))
    (root / "sources.json").write_text(json.dumps(meta, indent=2))
    print(loaded.storage.shape, meta["unique_sequences"])


if __name__ == "__main__":
    pool(Path(sys.argv[1]))
