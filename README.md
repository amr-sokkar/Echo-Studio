# Echo Studio

**How much of a person's movement can a radar recover from a handful of reflections?** Echo Studio lets you compare a scripted 3D human with an avatar reconstructed from simulated 60 GHz radar echoes. Pause the same movement, switch models, and see where the estimated joints drift or a fall alert fires.

## Try the interactive demo

[Download the standalone viewer](https://raw.githubusercontent.com/amr-sokkar/Echo-Studio/main/reports/Echo/Echo-Studio.html) and open the saved HTML file in a WebGL 2 browser. If you see source text, save the page as `Echo-Studio.html` first. The viewer contains the scene, rendering library, and precomputed model outputs. It runs offline without Python or radar hardware.

1. Play a fall at **0.25×**. Compare the simulated person on the left with the AI reconstruction on the right.
2. Pause and enable **Points** and the **Error map**. The points show radar detections. Joint colors show distance from the scripted pose, from teal at zero to red at 40 cm.
3. Switch between the three models at the same frame. Try **24** instead of **48** coherent loops to see how a shorter capture changes the range–Doppler map.
4. Try **Stress · Fast sit** at 48 loops with the full model. Watch for a false alarm during a fast but deliberate movement.

## From echoes to an avatar

```mermaid
flowchart LR
    A[Scripted motion] --> B[33 moving scatterers]
    B --> C[Simulated radar echoes]
    C --> D[Range, speed and direction]
    D --> E[Detected peaks]
    E --> F[Point encoder and temporal memory]
    F --> G[17 estimated 3D joints]
    G --> H[Animated avatar]
    F --> I[9 activity scores]
    I --> J[Fall alert]
```

The [simulator](echo/scenes.py) places scatterers at joints and bone midpoints. The [receiver](echo/signal.py) processes complex signals from 12 virtual antenna channels. The [neural network](echo/learn.py) receives detected peaks, including position, radial speed and reflected power. The full model uses a gated recurrent unit (GRU) to remember prior frames.

The alarm requires two consecutive observed frames in which falling ranks first with a score of at least 0.60. The scores are uncalibrated. The avatar's appearance is an artistic choice.

## What the experiment found

The [saved evaluation](reports/Echo/metrics.json) covers 70 held-out synthetic scenes, 7,840 frames and three training seeds. Joint error is the mean 3D distance between corresponding predicted and scripted joints. Macro-F1 gives each activity equal weight.

| Model | Mean joint error ↓ | Activity macro-F1 ↑ |
| --- | ---: | ---: |
| Full radar + GRU | **15.48 cm** | 0.791 |
| GRU without elevation input | 18.79 cm | **0.842** |
| Single frame | 20.58 cm | 0.652 |

Adding elevation reduced joint error in 64 of 70 scenes, while average activity macro-F1 fell. The two tasks reward different aspects of the reconstruction. The [evaluation code](echo/score.py) also measures fall timing and false alerts separately.

**Research limits.** Training and evaluation share scripted motion families. Only ten held-out clips contain falls. Room geometry is illustrative, the wave animation is slowed for visibility, and the receiver uses idealized channels. Real-world pose accuracy and alarm reliability remain unverified. This prototype is unsuitable for safety monitoring.

## Run the tests and rebuild

The Python workflow was tested with Python 3.13. Run these commands from the repository root in a fresh virtual environment. The included model weights and synthetic fixtures are sufficient for both steps.

```sh
python -m pip install -r requirements.txt
python -m unittest echo.test_signal
python -m echo.build
```

The build writes [reports/Echo/Echo-Studio.html](reports/Echo/Echo-Studio.html). Open that file locally to view the result.

The viewer bundles [Three.js](echo/vendor/LICENSE) under its MIT license.
