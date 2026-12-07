# data/

Runtime data lives here and is **not** committed: self-play training records
(`*.bin`, 32 bytes per position, format in `engine/src/dataformat.h`), training
runs and logs. Everything in this directory can be regenerated with the
`datagen` and `train` tools (see `docs/TRAINING.md`).
