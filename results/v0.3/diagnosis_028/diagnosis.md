# Sensor diagnosis: real vs rendered points on ground-truth objects

Scenes: 028. Objects: detectable GT, <= 50 m, >= 5 real points. Detection: class-agnostic, score >= 0.5, 2 m match. Point ratio = render points / real points in the box.

## Whole sweep

| offset (m) | points real | points render | render / real |
|---|---|---|---|
| (0.0, 0.0, 0.0) | 1111272 | 1118855 | 1.007 |
| (0.0, 0.0, 1.0) | 1111272 | 1114755 | 1.003 |
| (0.0, 1.0, 0.0) | 1111272 | 1118175 | 1.006 |
| (0.0, 2.0, 0.0) | 1111272 | 1117992 | 1.006 |
| (0.0, 3.0, 0.0) | 1111272 | 1117054 | 1.005 |

## By range, true pose (all points)

| range (m) | count render / real | mean intensity real | mean intensity render |
|---|---|---|---|
| 0-10 | 1.029 | 19.2 | 20.1 |
| 10-20 | 1.002 | 29.2 | 29.3 |
| 20-30 | 1.002 | 16.6 | 16.9 |
| 30-40 | 1.005 | 22.6 | 21.8 |
| 40-50 | 0.991 | 24.7 | 22.8 |
| 50-60 | 0.968 | 23.0 | 20.2 |
| 60-80 | 0.887 | 20.9 | 18.3 |

## On objects, by sensor pose

| offset (m) | objects | median point ratio | objects with < 5 render points | median intensity real | median intensity render |
|---|---|---|---|---|---|
| (0.0, 0.0, 0.0) | 313 | 1.05 | 7% | 13.1 | 13.7 |
| (0.0, 0.0, 1.0) | 313 | 0.72 | 7% | 13.1 | 12.3 |
| (0.0, 1.0, 0.0) | 313 | 1.05 | 7% | 13.1 | 13.9 |
| (0.0, 2.0, 0.0) | 313 | 1.00 | 7% | 13.1 | 13.9 |
| (0.0, 3.0, 0.0) | 313 | 0.97 | 6% | 13.1 | 14.1 |

## Lost vs kept objects, true pose

Lost = detected on the real sweep, missed on the render. Kept = detected on both.

| group | objects | median range (m) | median real points | median point ratio | median intensity real | median intensity render | median intensity ratio | median best score real | median best score render | median point error render->real (cm) | median point error real->render (cm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kept | 140 | 15.5 | 834 | 1.05 | 8.6 | 12.0 | 1.45 | 0.79 | 0.71 | 4.9 | 4.7 |
| lost | 45 | 26.9 | 302 | 1.02 | 12.1 | 14.0 | 1.13 | 0.63 | 0.40 | 8.7 | 8.5 |
| gained (render only) | 17 | 43.2 | 114 | 1.09 | 22.2 | 22.7 | 0.99 | 0.41 | 0.58 | 9.9 | 9.4 |

## Lost share by range, true pose

| range (m) | detected on real | lost on render | lost share |
|---|---|---|---|
| 0-20 | 102 | 8 | 8% |
| 20-40 | 77 | 34 | 44% |
| 40-50 | 6 | 3 | 50% |
