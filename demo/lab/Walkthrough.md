# Record the live demo · target 1:55

Open [Spacecraft Pose Lab](index.html) in a browser. Use full screen. Click the camera icon, enter your full name, enable the camera and drag the preview to an empty corner. Keep your face and name visible while speaking for at least one full minute. Start your screen recorder with the microphone enabled. The lab only previews your camera.

Use these as talking points. Pause briefly for each effect and skip reading the numbers on the controls.

| Time | What to do | What to say |
| --- | --- | --- |
| 0:00–0:15 | Start on SOHO. Rotate it slightly. Click the right solar panel. | “I’m [full name]. Imagine trying to dock with this spacecraft. We need to know where it is and which way it’s facing. What happens when glare hides the very edge we need?” |
| 0:15–0:30 | Reduce glare to zero, then raise it. Click **Sweep light**. | “Watch the small grid. Each colored square shows where the camera has lost detail. We asked whether a second camera could help in those regions.” |
| 0:30–0:48 | Press **2**. Let it rotate. Click **Stop motion**, wait a second, then drag the model. | “An event camera responds to changes in brightness. Stop the motion and the signal fades. Turn the spacecraft again and its edges light up. That’s useful, but it depends on what’s changing.” |
| 0:48–1:06 | Press **3**. Raise glare. Toggle **Use equal weights**, then **Enable clipping gate**. | “Our gate uses that glare map to decide how much to rely on events. Without the gate, both sensors get equal weight. Turn it back on and the highlighted patches shift toward events.” |
| 1:06–1:24 | Press **4**. Increase landmark noise, then click **Remove noise**. | “The final step turns landmarks into a position and orientation. Here I’m deliberately moving the orange points. Watch the rotation error fall when I remove that noise. This is a live geometry demonstration.” |
| 1:24–1:48 | Click **Compare all results**. Sort by simulated error and then real error. | “Here are the actual experiments. We tested all eleven approaches across three spacecraft. Attention with a glare signal won in simulation. In the lab, RGB alone beat every fusion method. Training RGB with glare cut its real rotation error from about 65 degrees to 32.” |
| 1:48–1:55 | Close results and drag the model once more. | “Glare tells us when RGB struggles. We still need to measure whether the other camera is reliable.” |

Stop recording before 2:00. The measured scores come from saved experiments. The interactive views illustrate the mechanisms and do not run the trained network.
