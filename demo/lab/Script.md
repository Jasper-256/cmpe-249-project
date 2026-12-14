# Presentation script

## 1. Docking with SOHO

Imagine you're docking with this spacecraft, SOHO. You need to know where it is, and which way it's facing.

## 2. Glare sweep

Now watch the right solar panel. As the glare sweeps across it, the edges disappear into white.

## 3. Clipping map

The colored squares on the grid show where the camera has lost detail. Could that map tell us when to trust a second sensor?

## 4. Event camera

Here's our event camera simulation. Each pixel reports a change in brightness. Mint means brighter, orange means darker.

## 5. Stop motion

Let's stop the motion. The spacecraft is still there, but the signal fades.

## 6. Restore motion

Turn it again, and the outline comes right back.

## 7. Equal weights

So how do we combine the cameras? We can start by giving both sensors equal weight everywhere.

## 8. Clipping gate

Now switch on our clipping gate. In the orange patches, glare makes the color image less reliable.

## 9. Event weights

The gate gives more weight to events there. But are those events reliable?

## 10. Pose solver

Here's why that matters. We use landmarks on the spacecraft to estimate its position and orientation.

## 11. Landmark noise

I'll move the orange points away from their true locations. Watch the rotation error rise.

## 12. Experiment

We tested eleven methods on three spacecraft. Orange dots show mean rotation error.

## 13. Simulated glare

In simulated glare, attention with a clipping bias had the lowest rotation error, just four point three degrees.

## 14. Real sequences

Across twenty-four real lab sequences, the color camera alone beat every fusion method.

## 15. Event augmentation

In simulation, the spacecraft was thirty-seven times as active as the background. Adding noise and dropping events brought that ratio down to two point six, close to the lab's one point nine.

## 16. Glare training

For the color camera, training with glare cut real rotation error in half, from sixty-five degrees to thirty-two.
