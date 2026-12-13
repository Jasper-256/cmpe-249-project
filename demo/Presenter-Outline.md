# Spacecraft pose under glare

**Presenter outline · CMPE 249 · 1:58**

Keep your face and full name visible in the lower right while speaking for at least 60 seconds. Aim for the full take. At 1080p, a 480 × 360 camera box at x = 1380, y = 660 leaves the graphics clear. The MP4 is silent. Start recording at 0:00, speak in your own words and wrap up by 1:57.

### 0:00–0:07 · Open with the problem

“I’m [name]. Can a second camera help us dock when glare hides the spacecraft?”

### 0:07–0:20 · Compare the two SOHO predictions

Compare the green reference with the orange prediction. The RGB model missed by 2° here, then by half a turn. Docking requires both position and orientation.

### 0:20–0:33 · Follow the right panel

Watch glare wash out the solar panel. The event camera detects brightness changes. You can still trace the edge. Green rings mark known landmarks.

### 0:33–0:46 · Explain the gate

Brighter squares mean more pixels went white. Our gate gives events more weight in those patches. The model uses landmarks to estimate the pose.

### 0:46–0:57 · Set up the test

We trained 11 configurations per spacecraft in simulation, then froze the 33 models and tested them on 24 real lab sequences from FRESH.

### 0:57–1:09 · Read the synthetic results

Shorter bars mean less rotation error. In simulated glare, RGB averaged 12° and the gate about 6°. Attention with a clipping bias reached 4.3°.

### 1:09–1:20 · Call out the reversal

Watch the scale change. In the lab, RGB alone beat every fusion method. It averaged 31.5° of error, compared with 43.2° for our gate.

### 1:20–1:32 · Isolate the glare map

Adding the map to the learned gate gave no clear benefit. For the simpler clipping gate, disabling the map reduced error by 5.9° across sequences.

### 1:32–1:45 · Show the missing outline

Satty’s outline almost disappears in the real example. Across all three targets, event-only error jumped from about 5° in simulation to 109° in the lab.

### 1:45–1:58 · Finish with the lesson

Even RGB met both the angle and position targets just 24% of the time. Glare tells us when RGB struggles. We still need to check whether we can trust the events.

## Notes for rehearsal

- The opening poses are individual examples from the saved RGB-only model. The charts report means across frames.
- The 1:20 comparisons weight each of the 24 sequences equally. The +0.8° interval crosses zero (95% bootstrap interval from −1.65° to +3.47°). The −5.9° result comes from zeroing the clipping map for the same trained model.
- The activity crops are illustrative examples from different viewpoints. The event-only scores compare augmented synthetic validation and real testing across all three spacecraft.
- Meeting both accuracy targets requires rotation error within 10° and position error within 10 mm.

[Model results](https://github.com/Jasper-256/cmpe-249-project/blob/0a8a148c4f8be233dd872764dad5dbcbe61b545d/outputs/report/progress_data.json) · [Paired tests](https://github.com/Jasper-256/cmpe-249-project/blob/0a8a148c4f8be233dd872764dad5dbcbe61b545d/outputs/real-v2/analysis_primary.json) · [SOHO examples](https://github.com/Jasper-256/cmpe-249-project/blob/f88eaff00775417d3136fc34f827b7afb8a4ab7b/outputs/diagnostics/soho/soho_overlays.png) · [Event crops](https://github.com/Jasper-256/cmpe-249-project/blob/f88eaff00775417d3136fc34f827b7afb8a4ab7b/outputs/diagnostics/event_stats/fig1_activity_examples.png)
