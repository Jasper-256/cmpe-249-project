# Record the live presentation

Open [Spacecraft Pose Lab](index.html). The silent and narrated versions use the same 16 steps. Click **Play narration** on step 1 to rehearse the 1:54 run. For a manual take, return to step 1 with narration off. Press **Space** or **→** at each cue below. Press **←** to go back. The current demonstration plays and waits for you. The step counter opens a menu for jumping directly to a cue.

Use the camera icon to show your full name and face. Record the screen and your microphone separately from the app. Speak on camera for at least 60 seconds. You can turn off the preview when the measured results begin at 1:12 if it covers the charts. Keep the entire take under two minutes. Replace the opening sentence with your introduction to leave room for your name.

## Cue sheet

The [spoken script](Script.md) follows the recorded voice. Use the timings as pacing guides. For a two-minute take, leave the filters on **All targets** and use the default comparisons. The point positions illustrate average angles from the experiments. They do not reproduce individual predictions.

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
| 12 | 1:12 | Show the three models and the size of the test set. | We tested eleven methods on three spacecraft. Orange dots show mean rotation error. |
| 13 | 1:19 | Point out the shortest arcs and the 4.3° result. | In simulated glare, attention with a clipping bias had the lowest rotation error, just four point three degrees. |
| 14 | 1:26 | Show how RGB moves into first place. | Across twenty-four real lab sequences, the color camera alone beat every fusion method. |
| 15 | 1:32 | Follow the highlighted cards from simulation to augmented data to the lab. Leave Contrast and All targets selected. | In simulation, the spacecraft was thirty-seven times as active as the background. Adding noise and dropping events brought that ratio down to two point six, close to the lab's one point nine. |
| 16 | 1:46 | Finish on RGB. The mint points sit closer to the white reference rings. Both runs included noise and blur. | For the color camera, training with glare cut real rotation error in half, from sixty-five degrees to thirty-two. |

## Interactive comparisons

- **Steps 13–14** — Drag any spacecraft to turn all eleven together. Click a tile or a method in the list to enlarge it. Click again to restore the grid. Choose a target to show only that spacecraft’s measurements.
- **Step 15** — Click an image to change examples, or select a spacecraft to filter the measured medians. The first two images show the same simulated frame before and after augmentation. The lab image is a separate recording. **Isolated pixels** shows a remaining mismatch. After augmentation, 48% of active pixels had no active neighbor, compared with 9% in the lab. The contrast comparison measures how closely the inputs match. It does not establish a gain in pose accuracy.
- **Step 16** — Click the model to split the two training runs onto separate spacecraft. Switch between RGB and mean fusion to see both matched comparisons. Stop recording here. Advancing again returns to step 1.

Exploring a model pauses active narration. **Resume tour** restores the scripted view. Press **Escape** to stop the voice and stay on the current step.
