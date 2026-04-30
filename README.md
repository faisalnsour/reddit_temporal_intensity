# reddit_temporal_intensity

Code accompanying *Self-Excitation Without Preferential Attachment: A Nested Point-Process Test of Attention Dynamics on Reddit*.

## Overview
Fits a four-model hierarchy of point processes (homogeneous Poisson, inhomogeneous Poisson with exponential decay, Hawkes, count-augmented Hawkes) to Reddit comment arrival data.

## Data
Reddit data from the Pushshift archive (Baumgartner et al., 2020). Preprocessed point-process arrival times available at [data archive URL].

## Reproducing the paper
1. Install dependencies: `pip install -r requirements.txt`
2. Download data (see `data/README.md`)
3. Run `python preprocess.py` to convert raw dumps to arrival-time format
4. Run `python fit_hawkes.py` to fit the four models per post
5. Run `python make_figures.py` to generate paper figures

## Citation
[Bibtex entry here once published]

## License
MIT
