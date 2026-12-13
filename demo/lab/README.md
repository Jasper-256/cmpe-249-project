# SAGA · Spacecraft Pose Lab

Open **[index.html](index.html)** in a current desktop browser with WebGL 2. The single file includes Three.js, all three models, the benchmark data and the narrated tour. It runs offline without an install or server. Use the [recording walkthrough](Walkthrough.md) for a two-minute presentation.

Drag to rotate, scroll or pinch to zoom, and choose SOHO, Cassini or Satty below the scene. Use **1–5** to jump between chapters, **WASD** to rotate, **R** to reset the current model, and **+ / −** to zoom. The camera icon adds a draggable, local preview and name label. No camera is requested until you click **Enable camera**. A separate screen recorder must capture your microphone and screen.

## One presentation, two ways to advance

Press **Space** or **→** to advance and **←** to go back. You can also click the small arrows beside the step counter. Each silent step runs its own demonstration and waits for you. Click the step counter to jump to any of the 18 cues. **Results** in the header goes to step 13. **All results** in the footer opens the sortable reference table.

Choose **Play narration** to hear the voice starting at your current cue. The full run takes 1:58. While narration plays, these shortcuts also seek the audio. Dragging a model or changing a simulation or result control pauses narration. Resume restores the scripted view. Escape closes the player without leaving the current step. Playback ends on the final chart.

| Steps | Time | What to watch |
| --- | --- | --- |
| 1–3 | 0:00 | Glare sweeps across SOHO and the clipping grid follows it. |
| 4–6 | 0:22 | SOHO stops and starts. The event signal fades and returns. |
| 7–9 | 0:40 | Satty switches from equal sensor weights to local clipping-based weights. |
| 10–12 | 1:00 | Noise displaces Cassini’s landmarks, then the solver recovers the pose. |
| 13–15 | 1:16 | Inspect the test set, then compare all 11 methods in simulation and the lab. |
| 16–18 | 1:36 | Explore the transfer gap, compare glare training and trace each method’s rank. |

For a live take, use the [cue sheet](Walkthrough.md) and leave narration off. Muting playback also lets you use the automatic timing with your own voice. The assignment requires at least 60 seconds of a real presenter speaking on camera with their full name visible.

## Reading the comparison views

The default view represents frame-weighted means across all three spacecraft on a common SOHO model. Choosing a spacecraft switches both the mesh and the scores to that target. The mint rings mark projected reference points. Orange points rotate around the center by the measured mean rotation error for each method. The training overlay uses white rings for the reference, orange for training without glare and mint for training with glare. Both conditions included noise and blur.

The angles come from the saved reports. The shared axis and point locations illustrate the size of each error. The reports do not specify a representative frame, direction of error or individual predicted landmarks. The rank chart sorts the unrounded means. Values shown to one decimal place can appear tied.

## What runs live

- **Glare** adds a moving highlight to a rendered spacecraft. Click a location or sweep the light. The map bins saturated foreground pixels into a 16 × 16 grid, using the project's threshold of 254 out of 255 in any RGB channel. The live fraction uses visible target pixels in the sensor crop as its denominator.
- **Event camera** compares log brightness against a per-pixel reference. Crossing the contrast threshold fires an event and resets the reference. The display briefly retains events so motion is easy to see. The camera approximation samples rendered frames and omits hardware noise and timing effects.
- **Fusion gate** applies the initial weighting rule from the [project implementation](../../src/saga_pose/models/fusion.py). RGB weight is `1 / (1 + exp(strength × clipping))`, with initial strength 5 and zero bias. The visual blend applies these weights to colors for illustration. Training uses feature maps and learns per-channel parameters.
- **Pose solver** samples 3D landmarks on the mesh, projects them using the current camera, adds controlled 2D noise and fits rotation and translation by nonlinear least squares. The orange dots are observations and the mint rings are reprojected estimates. This diagnostic starts from a perturbed reference pose. The live angle measures the fitted pose against the simulated reference.

The browser runs these demonstrations without neural network checkpoints. Changing a control cannot change the measured benchmark.

## Evidence

The benchmark is the augmented single-seed study at [0a8a148](https://github.com/Jasper-256/cmpe-249-project/tree/0a8a148c4f8be233dd872764dad5dbcbe61b545d/outputs). It covers 11 configurations × 3 spacecraft, 1,920 augmented synthetic validation frames and 7,894 real frames in 24 sequences. The primary solver is EPnP. Select **All results** to compare every method and sort the columns. The synthetic validation set was used to select checkpoints. Real data were evaluated separately.

[prepare.py](prepare.py) calculates each row from the corresponding three synthetic and three real reports, weighting by frame count. It checks the values against the [saved summary](https://github.com/Jasper-256/cmpe-249-project/blob/0a8a148c4f8be233dd872764dad5dbcbe61b545d/outputs/report/progress_data.json). Joint success requires rotation within 10° and translation within 10 mm on the same frame. The displayed rotation errors are means.

## Development

From this directory, run `npm ci`, `node --test`, and `npm run build` to regenerate the standalone page. The checked-in [geometry](src/geometry.json), [results](src/results.json) and [narration](src/tour.mp3) are enough for a normal build. Edit the files in [src](src) and rebuild to change the experience.

The [script](src/narration.json) gives the start time in seconds for each voice cue. [choreography.js](src/choreography.js) maps the audio clock to camera poses, control values and comparison charts. [steps.js](src/steps.js) maps the same cues to manual steps. To change the voice, run `python narrate.py` in an environment with Kokoro 0.9.4, its English language model, PyTorch, NumPy, SoundFile and FFmpeg. It uses the Kokoro-82M `af_heart` voice, checks for overlapping cues and exports the 118-second MP3. Rebuild with `npm run build` to embed the new audio.

To regenerate the geometry and scores, use a Git clone containing the experiment commit above and the 12.5 MB [models archive](https://zenodo.org/records/15861758/files/models.zip?download=1). The import verifies the archive against the project manifest. From this directory run

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with scikit-image --with fast-simplification python prepare.py /path/to/models.zip
npm run build
```

## Credits

Advait Shinde and Jasper Morgal · CMPE 249 · San José State University.

Geometry derived from the [FRESH dataset](https://doi.org/10.5281/zenodo.15861758) by Mohsi Jawaid, Marcus Märtens and Tat-Jun Chin, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). SOHO uses the assembled scaled components. Satty uses the print mesh. Cassini uses a surface reconstructed from the aligned dense points. The models were simplified, normalized and recolored for this demonstration. The background and material finishes are illustrative. Three.js is distributed under its MIT license, included in the HTML.
