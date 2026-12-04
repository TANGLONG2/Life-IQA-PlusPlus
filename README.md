# Life-IQA++

Checkpoints, logs and source code for paper:'[Life-IQA++: Boosting Blind Image Quality Assessment via GCN-enhanced Layer Interaction and Flexible Hierarchical Expert Specialization](https://arxiv.org/abs/2611.25510)'


## Dependencies
The code is implemented on Ubuntu20.04 CUDA11.8.
```bash
conda env create -f environment.yml
```

## Usage



#### Swanlab

This project use [Swanlab](https://swanlab.cn/) to log information and report. Remember to adjust the code in main.py to suit your research.

### Training

```bash
./train_test.sh
```

## Citing Life_IQA++

If you find this project helpful in your research, please consider citing our papers:

```text
@misc{tang2026lifeiqaboostingblindimage,
      title={Life-IQA+: Boosting Blind Image Quality Assessment via GCN-enhanced Layer Interaction and Flexible Hierarchical Expert Specialization}, 
      author={Long Tang and Guoquan Zheng and Huiyu Duan and Jie Hao and Yucheng Zhu and Liang Yuan and Xiongkuo Min and Guangtao Zhai},
      year={2026},
      eprint={2611.25510},
      archivePrefix={arXiv},
      primaryClass={eess.IV},
      url={https://arxiv.org/abs/2611.25510}, 
}

```

## Acknowledgement

We borrowed some parts from the following open-source projects:

* [DEIQT](https://github.com/narthchin/DEIQT)



