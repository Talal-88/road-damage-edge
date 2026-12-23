# Data

## Source

[RDD2022](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547)
by Arya, Maeda, Ghosh, Toshniwal and Sekimoto ([paper](https://arxiv.org/abs/2209.08538)). The
[authors' GitHub page](https://github.com/sekilab/RoadDamageDetector) says the images are under
CC BY-SA 4.0. The Figshare page does not state a license. The dataset is not part of this repository.

The US photos show a Google watermark, so they should not be used as pictures in the README or demo.

## Commands

```powershell
uv run rde download
```

```powershell
uv run rde prepare
```

```powershell
uv run rde check-data
```

The download is about 2.65 GB. It fetches six parts of the 13 GB archive and leaves out Norway,
which is 10.6 GB on its own. An interrupted download continues where it stopped.

## Splits

| Split | Photos | No damage | Longitudinal | Transverse | Alligator | Pothole |
|---|---|---|---|---|---|---|
| `train` | 14,311 | 3,416 | 10,754 | 6,483 | 5,154 | 0 |
| `val` | 1,791 | 444 | 1,360 | 766 | 624 | 0 |
| `test` | 1,791 | 467 | 1,258 | 816 | 634 | 0 |
| `new_damage` | 1,824 | 0 | 552 | 495 | 1,329 | 2,810 |
| `new_place_india` | 6,176 | 4,483 | 1,084 | 45 | 1,376 | 0 |
| `new_place_china_drone` | 2,337 | 482 | 1,407 | 1,245 | 285 | 0 |

The last four columns count boxes. "No damage" means no box of these four types.

- **`train`, `val`, `test`:** Japan, United States, Czech Republic and China (motorbike), split
  80/10/10 within each country.
- **`new_damage`:** photos with potholes from the same countries. The model never sees a pothole
  in training.
- **`new_place_...`:** countries or viewpoints that are never trained on. Their pothole photos are
  left out, so only the place is new.

Another 1,994 photos are not used: 1,594 pothole photos from India and China (drone), and 400 photos
that look nearly the same as a pothole photo.

`rde check-data` prints a fingerprint of the splits. For the table above it is `2d4a64d63e67`. If
yours differs, the splits are not the same and scores should not be compared.

## Near-identical photos

Many photos were taken moments apart from a moving vehicle. If one is in training and its twin in
the test, the test score is too good.

The file numbers do not help, because they are shuffled. Instead, each photo gets a 256-bit
fingerprint (a difference hash), and photos that differ in at most 56 bits are linked. Linked photos
always stay together. The limit was picked by looking at sample pairs. At 56 the largest group has 66
photos, while at 64 unrelated photos start to chain together into groups of up to 589.

## Corruptions

`rde corrupt` and the later robustness tests use the same code.

- **Motion blur:** averages along a line in a random direction.
- **Glare:** adds a bright spot at a random position.
- **Low light:** darkens the scene and adds photon noise.

Each has levels 1 to 3. The photo's name sets the random details, so results are repeatable.

## Limitations

- The fingerprint can miss two photos of the same spot when the view has shifted a lot, so some
  leakage may remain.
- The official test photos have no public labels, so the scores here cannot be compared with the
  RDD2022 challenge results.
- Labels such as faded markings, manhole covers and repairs are ignored. Those photos can count as
  "no damage".
- India has only 45 transverse cracks, too few for a reliable score on that class.
- The corruptions are simulated and do not replace real photos taken in bad conditions.
