# Leader arms

The default controller (`--control leader`): a YAM teaching handle per follower,
over its own CAN interface. Each follower copies its leader's joint positions at
100 Hz, and the follower gripper follows the leader trigger.

--8<-- "assets/fig/leader_follower.svg"

*Each follower copies its leader's joint positions at 100 Hz, and the leader trigger drives the gripper.*

```bash
rd teleop                  # practice, no recording
rd record                  # record takes
rd record --arms single    # left arm only
```

Leader arms need their CAN interfaces (`can_leader_l`, `can_leader_r`) next to the
followers'; see [Assembly](../assembly.md#arms).

- Press the **button on any leader arm** to start a take, and again to stop and save
  it; after a take, press it to start the next or **`q`** to end the session.
- Mark the take with the **top** (success) or **bottom** (failure) leader button.
- In `rd teleop`, the button sends all arms home.

!!! warning "Gripper — Risk of Mechanical Damage"
    The follower gripper is mapped directly from the leader trigger (0 → open,
    1 → closed). Do not hold the trigger fully depressed. See
    [Safety](../safety.md#gripper-control).
