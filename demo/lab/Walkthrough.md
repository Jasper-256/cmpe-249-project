# Record the live presentation

Open [Spacecraft Pose Lab](index.html). The silent and narrated versions use the same 18 steps. Click **Play narration** on step 1 to rehearse the 1:58 run. For a manual take, return to step 1 with narration off. Press **Space** or **→** at each cue below. Press **←** to go back. The current demonstration plays and waits for you. The step counter opens a menu for jumping directly to a cue.

Use the camera icon to show your full name and face. Record the screen and your microphone separately from the app. Speak on camera for at least 60 seconds. You can turn off the preview when the measured results begin at 1:16 if it covers the charts. Keep the entire take under two minutes. Replace the opening sentence with your introduction to leave room for your name.

## Cue sheet

The script follows the recorded voice. Use the timings as pacing guides. For a two-minute take, leave the filters on **All targets** and use the default comparisons. The point positions illustrate average angles from the experiments. They do not reproduce individual predictions.

| Step | Start | What to show | Narration |
| --- | --- | --- | --- |
| 1 | 0:00 | Let SOHO turn into view. Introduce yourself by full name. | Imagine you're docking with this spacecraft, SOHO. You need to know where it is, and which way it's facing. |
| 2 | 0:07 | Show the glint crossing the panel. | Now watch the right solar panel. As the glare sweeps across it, the edges disappear into white. |
| 3 | 0:14 | Point out the grid over the saturated patches. | The colored squares on the grid show where the camera has lost detail. Could that map tell us when to trust a second sensor? |
| 4 | 0:22 | Follow the mint and orange edges. | Here's our event camera simulation. Each pixel reports a change in brightness. Mint means brighter, orange means darker. |
| 5 | 0:31 | Wait for the event signal to fade. | Let's stop the motion. The spacecraft is still there, but the signal fades. |
| 6 | 0:36 | Let the motion restart. | Turn it again, and the outline comes right back. |
| 7 | 0:40 | Start with both sensors weighted equally. | So how do we combine the cameras? We can start by giving both sensors equal weight everywhere. |
| 8 | 0:47 | Watch the orange patches appear. | Now switch on our clipping gate. In the orange patches, glare makes the color image less reliable. |
| 9 | 0:54 | Point out the local percentages. | The gate gives more weight to events there. But are those events reliable? |
| 10 | 1:00 | Show the aligned landmarks. | Here's why that matters. We use landmarks on the spacecraft to estimate its position and orientation. |
| 11 | 1:07 | Watch the live rotation error as the dots move. | I'll move the orange points away from their true locations. Watch the rotation error rise. |
| 12 | 1:12 | Let the pose line up again. | Remove that noise, and the estimate lines up again. |
| 13 | 1:16 | Show the three models and the size of the test set. | We tested eleven methods on three spacecraft. Orange dots show mean rotation error. |
| 14 | 1:23 | Point out the shortest arcs and the 4.3° result. | In simulated glare, attention with a clipping bias had the lowest rotation error, just four point three degrees. |
| 15 | 1:30 | Show how RGB moves into first place. | Across twenty-four real lab sequences, the color camera alone beat every fusion method. |
| 16 | 1:36 | Compare the two sets of arcs for events alone. | With events alone, average error jumped from five degrees in simulation to nearly a hundred and nine in the lab. |
| 17 | 1:44 | Follow the orange and mint dots back to the white rings. Both runs included noise and blur. | What did help? Training the color model with glare cut real error from about sixty-five degrees to thirty-two. |
| 18 | 1:52 | Trace RGB from ninth in simulation to first in the lab. | Color alone went from ninth to first. |

## Interactive comparisons

- **Steps 14–15** — Drag any spacecraft to turn all eleven together. Click a tile or a method in the list to enlarge it. Click again to restore the grid. Choose a target to show only that spacecraft’s measurements.
- **Step 16** — Choose another method to see its simulation-to-lab gap. Click a model to toggle the error markers.
- **Step 17** — Click the model to split the two training runs onto separate spacecraft. Switch between RGB and mean fusion to see both matched comparisons.
- **Step 18** — Choose any method on either side of the chart to follow its rank across the two datasets.

Exploring a model pauses active narration. **Resume tour** restores the scripted view. Press **Escape** to stop the voice and stay on the current step.
