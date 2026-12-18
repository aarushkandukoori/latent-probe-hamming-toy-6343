# How far does a latent weight probe reach on the Boolean hypercube

On a small synthetic binary classifier, the demo measures how many bits a fixed-radius l2 step on latent weights actually flips as the latent scale grows, and how much of the exact worst-case k-bit loss increase it finds.

Inspired by Tran, Navigating the Boolean Hypercube: Sharpness-Aware Minimization Directly in Discrete Loss Landscapes (arXiv:2611.36343). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/latent-probe-hamming-toy-6343/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Number of binary weights (bits) | 24 |
| Synthetic samples per dataset | 200 |
| Radius of the l2 latent step | 0.05 |
| Total probes run (all alphas) | 3400 |
| Exact worst loss increase, 1 bit flip (mean) | 0.04888 |
| Exact worst loss increase, up to 3 flips (mean) | 0.14152 |
| Mean bits flipped at smallest alpha | 18.96 |
| Mean bits flipped at largest alpha | 0.035 |
| Last alpha recorded as still flipping bits | 0.3162 |
| Found / exact worst increase (1 to 3 flips) | 0.7602 |
| Overlap with costliest single flips (fraction) | 0.6127 |
| Figure renderer used | stdlib-png |

- In this toy run with 24 binary weights, one l2 latent step of radius 0.05 flipped 18.96 bits on average at alpha 0.001, but only 0.04 bits on average at alpha 10.
- The number of flipped bits fell steadily as alpha grew, so the same step size reached very different Hamming distances depending only on the latent weight scale.
- The largest alpha where the step still flipped at least 0.5 bits on average was 0.3162 (0.51 flips). Bits still flipped at larger alpha, but less than once per probe on average.
- At the smallest alpha the loss increase was 0.6144, well above the exact worst-case increase over 3 flips of 0.1415, so the step went far outside the 3-bit neighborhood.
- When the step flipped 1 to 3 bits, it found on average 0.7602 of the exact worst-case loss increase for that many flips.
- The flipped bits matched the costliest single flips at a pooled rate of 0.6127, compared with a chance level of about 0.400.

## Limits

- This is a toy illustration on synthetic Gaussian data that the code generates (8 small datasets with fixed seeds), not the paper's data or models.
- The model is a tiny linear classifier with 24 binary weights and the exact reference only covers up to 3 bit flips, so nothing here carries over to real networks.
- It does not test, reproduce or evaluate the paper's method. It only illustrates the problem setting the paper describes.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
