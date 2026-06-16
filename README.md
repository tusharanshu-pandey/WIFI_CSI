# WiFi CSI + Drone Navigation

The drone I'm working with navigates using **cameras + IMU**. That's fine outdoors with good light, but it falls apart in the dark, in smoke/dust/fog, in visually repetitive spaces (every warehouse aisle looks alike), and indoors with no GPS. So the question here is: **can WiFi signals help a drone figure out where it is indoors?**

---

## Part 1: Literature

### 1. What CSI is, what it senses, and why it beats RSSI

Most setups use **RSSI (Received Signal Strength Indicator)**, a single scalar for a packet's total power, which is crude and jittery. **CSI (Channel State Information)** is far richer. Modern WiFi is MIMO-OFDM, sending data over many **subcarriers** (narrow frequency slices) across multiple antenna pairs. Per subcarrier, CSI reports the channel frequency response `H(f;t) = Σₙ aₙ(t)·e^(−j2πf·τₙ(t))`, a sum over the multipath components (each an attenuation `aₙ` and a delay `τₙ`) that collapses to one complex number `CSIᵢ = |CSIᵢ|·e^(j∠CSIᵢ)`, carrying an **amplitude** (attenuation) and a **phase** (delay). Because signals bounce off walls, furniture, people, and the drone itself (**multipath**), the pattern across subcarriers fingerprints the physical space at that instant. The survey (Ma et al., 2019) frames a CSI stream as a **4D tensor** (rx × tx antennas × subcarriers × packets-over-time), "an image of the channel," versus RSSI's lone scalar; DeepFi (Wang et al., 2015) makes the same point from the fingerprinting angle. One wrinkle for Part 2: not every card reports CSI. The common research tool, the **Intel 5300**, exposes 30 of its 48 OFDM subcarriers per antenna pair; with 3 antennas that's 90 amplitudes per packet, exactly the middle axis of the `[packets, 30, 3]` arrays I load later.

The survey lays out a **ladder of sensing tasks**: presence/intrusion, motion and fall detection, activity and gesture recognition, human identification, localization & tracking, even respiration. The key insight is that **different tasks live in different parts of the signal**. Coarse amplitude over *time* covers "is someone there / moving / did they fall." **Phase across antennas and subcarriers** carries direction-of-arrival, so localization leans on it. Steady tiny phase rhythms reveal breathing. This also predicts difficulty: big, strongly-moving things (walking, a fall) shove many subcarriers around and are easy, while fine or near-static signals (a gesture, identity, chest movement, precise location) need clean phase and are much harder.

### 2. How information gets pulled out of CSI

Raw CSI is messy, so a pipeline runs before any model sees it, in three stages. **Noise reduction:** sampling time offset (STO), sampling frequency offset (SFO), and cyclic shift diversity (CSD) corrupt raw phase, cleaned via multiple linear regression across subcarriers; outliers then get knocked out with median/moving-average/Hampel filtering. **Signal transform:** FFT / STFT / wavelet examine the *time-frequency of how CSI changes* (e.g. the Doppler signature of motion), not the carrier frequency. **Signal extraction:** turning the cleaned trace into features. The field's loudest theme is that **CSI phase is noisy and must be sanitized**. SpotFi (Kotaru et al., 2015) spends much of its method sanitizing time-of-flight estimates so STO/SFO offsets don't wreck the angle math. This is why DeepFi, and my Part 2, work from amplitude and sidestep raw phase.

### 3. Geometry vs. fingerprinting

The survey splits methods into **model-based** and **learning-based** (plus a hybrid middle); the two papers are clean examples of each.

**Model-based / geometric (SpotFi).** It works the geometry rather than memorizing. The **Angle of Arrival (AoA)** is the angle at which the direct-path signal hits the array; SpotFi estimates AoA with **time-of-flight (ToF)** per path, runs **MUSIC super-resolution** to separate overlapping paths, then picks the *direct* path pointing at the target. ~40 cm median error on commodity 3-antenna hardware, no fingerprint database. Being physics, it generalizes across rooms, *but* leans hard on a **known, stable antenna array**, since AoA is meaningless without exact antenna geometry.

**Learning-based / fingerprinting (DeepFi).** Collect labeled CSI at known spots **off-line**, then match new measurements **on-line**, with no geometry needed. The catch: it wants **lots of labeled data per location** and assumes the **training environment still matches test**. DeepFi's Hypothesis 1: CSI "maintain[s] stability at a stationary location but exhibit[s] variability between adjacent positions." The trade-off: geometry travels well but needs a fixed antenna setup; fingerprinting needs no physics but is only as good as its training data and breaks when the world drifts.

### 4. How ML helps, and where my Part 2 sits

Multipath indoors is too tangled to hand-model everywhere, which is why learning-based methods exist; detection becomes **classification**, estimation becomes **regression**. DeepFi's pitch: a deep network **learns features itself**: a deep belief network (4 hidden layers, greedy RBM pretraining) trained offline on the 90 amplitudes, localizing online via RBF-based probabilistic fusion over stored fingerprints. My Part 2 reuses DeepFi's *premise* (labeled CSI-amplitude fingerprints, amplitude-only, offline-train/online-predict) but stays at the **hand-feature + simple-classifier** level (summary stats into kNN / RandomForest). That's not DeepFi's contribution; it's the **baseline DeepFi compares against** (the FIFS / kNN methods in its evaluation). DeepFi replaces hand features with learned ones, so I reuse its premise while doing the opposite of its method.

---

## Part 2: Code Work

### The dataset (Widar 3.0)

I used Widar 3.0 (Zheng et al., "Zero-Effort Cross-Domain Gesture Recognition With Wi-Fi", MobiSys '19) from IEEE Dataport. It is a **device-free** gesture dataset, and that detail matters: one fixed transmitter and six fixed receivers (3 antennas each) watch a *person* who stands on a marked spot and performs a gesture. The CSI changes because the person's body perturbs the channel; the sensing hardware never moves. So it is exactly the "bolted-down sensor" setup, which is the crux of the drone reflection at the end of this section.

Each gesture instance is saved as six `.dat` files (one per receiver) in Intel 5300 format, named `id-a-b-c-d-Rx.dat`: `id` is the user, `a` the gesture, `b` the **torso location** (which of 8 marked spots the person stood on), `c` the face orientation, `d` the repetition, `Rx` the receiver. The torso locations are real floor coordinates relative to the transmitter at (0, 0), which is what lets me sanity-check the results against the geometry later. The dataset ships with a short list of empty/corrupt files; neither of my two subsets is on it, and the loader skips empties anyway.

I worked with two subsets:

- `20181115`: Room 1 (Classroom), User1, torso locations {6, 7, 8}, so **3 location classes**.
- `20181117`: Room 2 (Hall), User4, torso locations {1 to 5}, so **5 location classes**.

The task I picked is the simplest honest one the data supports: **predict the torso location (where the person stood) from the CSI**, within one room and one user so nothing else is confounded. Gesture, orientation, and repetition are all treated as nuisance and pooled.

### What I built

The raw `.dat` files are Intel 5300 CSI. Each file loads to `[packets, 30, 3]`, that is packets × 30 subcarriers × 3 receiver antennas. The pipeline is deliberately boring:

1. **Load.** Keep only receiver **Rx1** (one `.dat` per instance instead of fusing all six). For `20181115` that is 1800 instances, 600 per location.
2. **Features (amplitude only).** Take `|CSI|`, then per (subcarrier, antenna) compute the **mean and std over all packets**, and concatenate to a **180-length vector** (30 × 3 × 2). No phase, no sanitization, no tuning.
3. **Classify.** A `RandomForestClassifier` (200 trees), reporting accuracy and a confusion matrix.

### What happened

I ran it two ways on purpose, because the obvious split is misleading:

| Split | Accuracy | Chance | What it means |
|---|---|---|---|
| Random 70/30 | 0.944 | 0.333 | Optimistic. Near-identical repetitions of one condition leak across train and test. |
| Grouped by `a-b-c` | 0.878 | 0.333 | Honest. Whole conditions are held out, so no repetition leaks. |

(Numbers are for `20181115`, 3 classes. The 5-class `20181117` gave 0.911 on the random split.)

The honest number is **0.878 on 3 classes, about 2.6× chance**, and the small **leakage gap (about 0.067)** says the location signal is mostly real, not memorised repeats.

**The confusion matrix tracks the floor plan.** Grouped split, rows = true, columns = predicted:

```
        pred 6  pred 7  pred 8     recall
true 6 [  180     20      0  ]     0.90
true 7 [   31    140      9  ]     0.78
true 8 [    5      1    154  ]     0.96
```

The torso locations (transmitter at the origin) are 6 = (2.275, 1.365), 7 = (2.275, 2.275), 8 = (1.365, 2.275), so location 7 sits physically between 6 and 8. Sure enough, the far pair 6 vs 8 (about 1.29 m apart) is almost never confused (5 errors total, none in one direction), while location 7, adjacent to both, is the hardest class (recall 0.78). Closer spots have more similar multipath, so they confuse more. The model is picking up real spatial structure, not noise.

**The leakage sat exactly where the task is hardest.** The matrix above is the honest split, where 6 and 7 (the two closest spots) confuse 51 times. In the random split that same pair confused far less often, so the near-duplicate repetitions had mostly been propping up the 6-vs-7 call, which is the genuinely hard distinction. The 7 vs 8 pair stayed clean either way.

**The dumb features did surprisingly well.** Just the mean and std of amplitude per (subcarrier, antenna), with no phase and no DSP, is enough to fingerprint a fixed spot, because each location keeps a stable multipath signature when nothing in the room moves. That is the whole fingerprinting premise (the DeepFi idea from Part 1), and it is exactly the assumption a moving drone breaks.

### Limitations I chose on purpose

- **One receiver of six.** Using only Rx1 throws away the spatial diversity the other five would add.
- **Amplitude only, no phase.** Following DeepFi, I skip the noisy phase entirely (sections 2 and 3), so I never touch direction-of-arrival information.
- **Hand features, not learned.** Mean/std summary stats, which is DeepFi's *baseline*, not its deep net.
- **Discrete location classes.** Fine for a static person on marked spots, but a drone is always between spots (see the drone reflection below).
- **Room vs room would be confounded.** I could classify Room 1 vs Room 2, but Room 1 is User1 and Room 2 is User4, so the model might just learn the *person*. I stayed within-room to avoid that.

### Repo layout and how to run

```
.
├── README.md
└── code/
    ├── widar_csi.ipynb      load, inspect, features, classify, discuss
    ├── check_csiread.py     standalone loader sanity check
    ├── requirements.txt     csiread, numpy, scikit-learn, matplotlib
```

To reproduce: `pip install -r code/requirements.txt`, download the Widar 3.0 subsets (`20181115.zip`, `20181117.zip`) from IEEE Dataport and unzip them at the repo root, set `DATE` and `RX` at the top of the notebook, then Restart and Run All. The dataset is gigabytes, so it is gitignored rather than committed.

### What changes when the sensor is a moving drone

The assignment's required question: my dataset was collected with a static device, so what actually changes when the thing collecting CSI is a drone that moves, tilts, and vibrates? This is the part that matters most, so it gets real space.

Every method in Part 1 assumes a **bolted-down sensor**, and Widar is stricter still: fixed transmitter, fixed receivers, a *human* walks through to perturb the channel, and the hardware never moves. A drone **flips the roles: the sensor itself flies, tilts, and vibrates.** That's a far bigger domain shift than "static vs. moving target," and it attacks both method families at once:

- **Motion / Doppler shift:** a moving receiver injects frequency shifts static fingerprints never contained; location X at rest ≠ location X flown through.
- **Tilt and rotation:** antenna orientation changes the signal outright, so the same spot yields different CSI by yaw/pitch/roll. That's exactly what SpotFi's AoA depends on, so geometry is hit directly.
- **Vibration:** rotor vibration injects high-frequency noise into amplitude and especially phase.
- **Phase instability:** raw CSI phase already needs heavy sanitization when static (section 2); motion, tilt, and vibration together make it far worse, so the one channel SpotFi-style geometry relies on is the first to fall apart.
- **The drone is part of the environment:** its body and rotors reflect and block signal, and that pattern shifts as it moves.
- **Continuous vs. discrete locations:** training labels are fixed spots, but a drone is always *between* them; a classifier has no clean label for "in transit."
- **Domain shift / generalization collapse:** a model trained on static data hasn't seen the in-flight distribution, so accuracy can crater even when static tests looked great. The survey names this as an open challenge, the umbrella over the rest.

This is *why* the problem is still open: the fingerprinting premise ("same place → same signal") and the geometric premise ("a known, stable antenna array") both break the moment the receiver starts moving and tilting, and none of the three papers were built for that.