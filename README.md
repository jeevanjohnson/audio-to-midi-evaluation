# Audio-to-MIDI evaluation

Does separating instruments first help a model transcribe a song into MIDI notes?
This project compares note accuracy and runtime when the same model hears the
full mix, tracks separated by Demucs, or the original instrument tracks.

## Pipeline

1. Take seconds 30–60 of each song. Sum its **stems** (individual audio tracks)
   to make a **mix**. The aligned MIDI files give the reference notes.
2. Run each transcriber four ways where supported.

   | Pipeline | What the model hears | Which notes count as predictions |
   | --- | --- | --- |
   | Direct (E2E) | The full mix | All |
   | Separated (MOD) | Six tracks estimated by Demucs | All, labeled by track |
   | Filtered (MODFILTER) | The same six tracks | Only notes whose predicted instrument class matches the track |
   | Reference (ORACLE) | Original stems grouped by instrument class | All, labeled by class |

3. Match predictions to reference notes and record runtime and memory use.

## Preliminary results

On 20 clean [Slakh2100 test excerpts](docs/heldout-tracks.json), YourMT3+
scored higher on the full mix than after Demucs separation on all 20 songs.
Basic Pitch did so on 17. These are synthesized songs. The evaluation set
also informed a correction to bass pitches in the reference MIDI.

| Instrument-agnostic onset F1 | Direct | Separated | Filtered | Reference |
| --- | ---: | ---: | ---: | ---: |
| YourMT3+ | 0.8606 | 0.4278 | 0.5962 | 0.9041 |
| Basic Pitch | 0.4403 | 0.4150 | — | 0.5588 |
| Nemotron 3 Nano Omni (zero-shot) | 0.0141 | 0.0191 | 0.0134 | 0.0216 |

A match needs the same pitch and a start time within 50 ms. **Instrument-agnostic**
scoring ignores instrument labels and excludes drums. **Onset F1** is the harmonic
mean of precision (the share of predictions that matched) and recall (the share
of reference notes found). Counts are pooled across songs. Basic Pitch supplies
no instrument labels for filtering. Omni ran without fine-tuning.

Separation helped YourMT3+ find 278 more of the 7,114 reference notes, but it
also increased predictions from 6,585 to 21,745. Precision fell from 89.5% to
28.4%. Average runtime rose from 4.15 to 32.70 seconds per excerpt on a GTX
1660 SUPER, excluding warm-up.

[Run the experiment](docs/running.md) ·
[Local model results](results/heldout_main/tables.md) ·
[Hosted Omni results](results/heldout_omni/tables.md)
