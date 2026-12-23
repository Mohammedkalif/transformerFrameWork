# Troubleshooting and limitations

| Symptom | Cause and action |
| --- | --- |
| Import fails after installation | Run pip with the same Python interpreter as the application. Both distribution and import names are caliphflow. |
| Head dimensions or position bounds fail validation | Choose a width divisible by the query head count. With RoPE, each head needs an even width. Increase max_seq_len before building a model using a learned or sinusoidal table. |
| Padding affects loss | A padding mask controls attention keys and pooling. Replace padded cross-entropy labels with the ignore index (default -100). |
| Cached and uncached outputs differ | Enter evaluation mode, pass only the new chunk, preserve source memory and cover all past and current keys in the mask. Supply matching position IDs for padded or nonconsecutive positions. |
| Unknown component on load | Register the original factory before loading. Pass an explicit config when the export contains injected Python objects. |
| Cannot load weights or plot | Install the serialization extra to read SafeTensors and the plot extra for visualization. For PyTorch checkpoints use a supported runtime. |

The trainer runs in one process. Exact resume is supported at epoch boundaries
with reproducible input order. Beam search recomputes prefixes and has no
streaming mode. Sequence pooling requires a complete sequence. Tokenization,
dataset downloads and task metrics belong to the application. The examples
exercise correctness on small inputs and provide no throughput or quality guarantee.
