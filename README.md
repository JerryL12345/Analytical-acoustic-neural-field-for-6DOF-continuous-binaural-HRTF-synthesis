# AANF · Analytical Acoustic Neural Field

**Can a small set of equations describe how sound changes with direction at the ears?** This research prototype fits a direction-dependent head-related transfer function (HRTF) from measured impulse responses. It uses principal component analysis (PCA) to represent spectral shape and symbolic regression to express the component weights as functions of direction.

[Model fitting](AANF-HRTF.py) · [SOFA export](build_sofa_from_scratch.py) · [中文说明](#中文说明)

## Scope

The historical repository name mentions 6DoF. The code here models angular changes on a measurement sphere. It does not establish performance for listener translation or varying source distance.

For a different question, see [SAGE-HRTF](https://github.com/JerryL12345/SAGE-HRTF). That project asks how well a model can reconstruct directions withheld from a small set of personal measurements. This repository focuses on fitting an analytical representation to the available measurements.

## How the model works

1. Read source positions and left-ear head-related impulse responses (HRIRs) from a SOFA file.
2. Decompose left-ear log magnitudes into a mean spectrum and a set of basis spectra. Fit one symbolic expression for each of 24 principal components.
3. Evaluate the expressions at a query direction. Reflect the lateral coordinate to estimate the opposite ear. This symmetry assumption can miss anatomical differences between ears.
4. Reconstruct a minimum-phase response from each magnitude spectrum. Interaural time difference (ITD) needs separate treatment.

## Running the research scripts

Use a clean working directory and keep the source measurements separate from generated files. Several scripts use fixed filenames. Repeating a fit can replace earlier results.

| Script | Role |
| --- | --- |
| [AANF-HRTF.py](AANF-HRTF.py) | Fit the spectral model, reconstruct responses and report the fit error. |
| [get_pca_weights.py](get_pca_weights.py) | Extract the spectral basis for reconstruction. |
| [build_sofa_from_scratch.py](build_sofa_from_scratch.py) | Evaluate fitted expressions on a direction grid and export a SOFA file. |
| [get_itd.py](get_itd.py) | Fit a separate timing model from tabulated ITDs. |
| [inject_itd.py](inject_itd.py) | Apply timing information from measured responses to an aligned reconstruction. |

### Setup

From the repository root, create an isolated Python environment. PySR uses a Julia backend, so allow time and network access for first-time setup.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy h5py scikit-learn pandas sympy pysr
```

- Download the measured HRIRs from [HUTUBS](https://doi.org/10.14279/depositonce-8487). Put `pp1_HRIRs_measured.sofa` next to `AANF-HRTF.py`. This is a FABIAN manikin measurement. See the [dataset documentation](https://sofacoustics.org/data/database/hutubs/Documentation.pdf).
- Check the paths and fitting options in each script. The same subject, PCA basis, component order and preprocessing must be used throughout.

### Fit and export

Run these scripts from the repository root. The main script starts a full PySR search with an iteration budget of 10,000 across components. The PCA step is a useful first check before starting that search.

```bash
python get_pca_weights.py
python AANF-HRTF.py
```

The first command writes `pca_weights.npz`. The second writes `pysr_pc_summary.csv` and `AANF_reconstructed.sofa`. For a separate horizontal sweep, set `step = 1.0` in your local copy of `build_sofa_from_scratch.py` for a 360-direction trial. The original 0.001° step creates 360,000 directions and can require substantial memory.

```bash
python build_sofa_from_scratch.py
```

The exporter combines the fitted spectra with Woodworth delays and writes `AANF_Absolute_Math_360.sofa`. Inspect the predicted spectra for extreme values and non-finite outputs before rendering audio. A symbolic expression can behave poorly between measured directions.

### Optional timing experiments

- `get_itd.py` expects a separate `itd_training_data.csv` with columns `azimuth_deg`, `elevation_deg` and `itd_ms`. Its fit is independent of the horizontal exporter.
- `inject_itd.py` uses the measured and reconstructed files on the **same direction grid, in the same order**, to produce `AANF_with_ITD.sofa`. Use the reconstruction from the main script here.

## Interpreting the output

The printed `Global Mean LSD` summarizes left-ear log-spectral distortion on the fitted directions. The qualitative labels printed by the script are informal. It cannot establish accuracy on unseen directions, right-ear fidelity or perceptual equivalence.

For a generalization test, split the directions **before** fitting the basis and symbolic expressions. Evaluate the decoded responses for each ear on the held-out directions. Report the frequency range, the timing estimator and whether delays were estimated or copied from measurements. Using reference delays in the reconstruction would invalidate a test of ITD prediction.

## 中文说明

AANF 用主成分分析压缩频谱，再用符号回归描述方向与主成分权重的关系。当前实现以固定距离下的方向变化为研究对象。右耳使用镜像近似，主程序显示的 LSD 是左耳在拟合方向上的频谱误差。若要评估未知方向的重建能力，应先划分训练方向和测试方向，再拟合 PCA 与符号表达式。

## Data credit

F. Brinkmann et al. (2019), [The HUTUBS HRTF database](https://doi.org/10.14279/depositonce-8487), and the accompanying cross-validation study in the *Journal of the Audio Engineering Society*. The original measurements are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
