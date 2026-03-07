# $\mu$Transfer-FNO

This is the official implementation for ICML 2025 paper [Maximal Update Parametrization and Zero-Shot Hyperparameter Transfer for Fourier Neural Operators](https://proceedings.mlr.press/v267/li25do.html).

Our code is based on the [PINO codebase](https://github.com/neuraloperator/physics_informed). Our dataset is available at [muTransfer-FNO-data](https://huggingface.co/datasets/LDA1020/muTransfer-FNO-data/tree/main).

### Examples
To train FNO for Burgers' Equation, run `python train_fno_1d.py --config_path configs/burgers.yaml`.

To train FNO for Darcy Flow, run
```bash
python train_operator.py --log --config_path configs/darcy-train.yaml
python eval_operator.py --config_path configs/darcy-eval.yaml
```

To train FNO for Navier-Stokes Equation, run `python train_pino.py --log --config_path configs/NS.yaml`.

If you find this repository useful, please consider giving a star ⭐ and cite our paper.
```
@inproceedings{
li2025maximal,
title={Maximal Update Parametrization and Zero-Shot Hyperparameter Transfer for Fourier Neural Operators},
author={Shanda Li and Shinjae Yoo and Yiming Yang},
booktitle={Forty-second International Conference on Machine Learning},
year={2025},
url={https://openreview.net/forum?id=fHt4Nau7FW}
}
```
