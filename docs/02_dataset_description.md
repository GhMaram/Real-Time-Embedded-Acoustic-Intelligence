# Learning Experiment 02 — Dataset Exploration

## Objective

Understand datasets, features, labels, time-series
signals and their relationship with embedded memory.

This experiment is educational and does not define
the final application of the TinyML research project.

## Dataset

- Name: UCI Human Activity Recognition
- Source: https://archive.ics.uci.edu/dataset/240/
- Participants: 30
- Sampling frequency: 50 Hz
- Window duration: 2.56 seconds
- Window overlap: 50%

## Observed Results

| Parameter | Value |
|---|---|
| Training windows | 7352 |
| Input shape | (7352, 128, 6) |
| Labels shape | (7352,) |
| Data type | float32 |
| Samples per window | 128 |
| Sensor channels | 6 |
| Values per window | 768 |
| FP32 bytes per window | 3072 |
| Number of classes | 6 |

## Activity Distribution

| Activity | Windows |
|---|---:|
| Walking | 1226 |
| Walking upstairs | 1073 |
| Walking downstairs | 986 |
| Sitting | 1286 |
| Standing | 1374 |
| Lying down | 1407 |
| Total | 7352 |

## Embedded Memory Considerations

FP32 input storage:
128 x 6 x 4 = 3072 bytes

Theoretical INT8 input storage:
128 x 6 x 1 = 768 bytes

Theoretical input storage reduction: 75%

These values represent input tensor storage only,
not total AI runtime memory consumption.

## Technical Issue and Solution

Problem:
Matplotlib failed to display interactive graphs
because of a Tcl/Tk initialization error.

Solution:
Use the non-interactive Agg backend to generate
and save figures directly as PNG files.

## Skills Acquired

- Dataset loading using NumPy.
- Multidimensional arrays and tensor shapes.
- Features and labels.
- Time-series signal visualization.
- Class distribution analysis.
- Embedded memory estimation.
- Python debugging.

## Conclusion

Sensor data can be organized into fixed-size
time windows for neural network classification.

Input dimensions and numerical representations
directly influence embedded memory requirements.

The final industrial application will be selected
separately after completing the learning phase.
