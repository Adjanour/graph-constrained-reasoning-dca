# Attribution and license

This repository extends
[Graph-constrained Reasoning](https://github.com/rmanluo/graph-constrained-reasoning)
by Linhao Luo, Zicheng Zhao, Gholamreza Haffari, Yuan-Fang Li, Chen Gong,
and Shirui Pan. Their
[paper](https://arxiv.org/abs/2410.13080) was accepted at ICML 2025.

GCR-derived code includes the trie, decoding, model, and workflow components.
These files have been adapted; they should not be assumed identical to upstream.
Project additions include symbolic TypeOracle checks, alternative constraint
construction, and associated experiment and evaluation code. These descriptions
identify implementation scope, not claims of independently validated novelty.

Dataset references used by the research runners:

- WebQSP: Yih et al. (2016).
- ComplexWebQuestions: Talmor and Berant (2018).
- Preprocessed data: [RoG-webqsp](https://huggingface.co/datasets/rmanluo/RoG-webqsp)
  and [RoG-cwq](https://huggingface.co/datasets/rmanluo/RoG-cwq).

Dataset and model access and terms are separate from the source-code license.
See [LICENSE](LICENSE) and retain relevant upstream notices when redistributing.

```bibtex
@inproceedings{luo2025graph,
  title={Graph-constrained Reasoning: Faithful Reasoning on Knowledge Graphs with Large Language Models},
  author={Luo, Linhao and Zhao, Zicheng and Haffari, Gholamreza and Li, Yuan-Fang and Gong, Chen and Pan, Shirui},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning},
  year={2025}
}
```
