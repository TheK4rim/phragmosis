# Networks

## gen0-run2.pnn

The first phragmosis network: generation 0, training run 2 (details and all
measurements in [PROJECT_STATUS.md](../PROJECT_STATUS.md)).

| | |
| --- | --- |
| Architecture | 768 inputs per perspective → 128 (shared weights, SCReLU) → [side to move, other side] → 1 output |
| Format | quantised `.pnn` (feature transformer × 255, output layer × 64), 197,480 bytes |
| SHA-256 | `a5bba277b9453e178b7662b5e87fc412c3d08b8d24468bd13c694928e2d6cd08` |
| Training data | 2,700,314 positions from 34,426 phragmosis self-play games (handcrafted evaluation, 5,000 nodes per move) |
| Training | C++ trainer, λ = 0.5, score scale 171.9 cp (fitted), 15 epochs, batch 16384, seed 1; best validation loss 0.031339 at epoch 12 |
| Validation | SPRT [0, 10] Elo, α = β = 0.05, pentanomial, against the handcrafted evaluation at 4 s + 0.04 s per move (one thread, 16 MB hash each): **accepted** after 344 games, +174 =72 −98, +78.0 Elo (95 % confidence interval +46.5 to +110.9) |

The figure is relative to phragmosis' own handcrafted evaluation at that time
control on one machine; it is not a rating.

### It is not used unless you choose it

The engine loads a network by itself only from `networks/default.pnn` (or the
`PHRAGMOSIS_EVALFILE` environment variable); this file has another name on
purpose. The application uses the champion of its model registry, which is
the handcrafted evaluation until you promote a network. To use this one:

* UCI: `setoption name EvalFile value <path>/networks/gen0-run2.pnn`
* Application: *Engine Settings* → *Evaluation* → *Network file…* → this file,
  then *Save*.

The network was trained only on phragmosis' own games and is distributed
under the same licence as the rest of phragmosis (GPL-3.0-or-later).
