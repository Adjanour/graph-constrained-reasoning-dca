# External resources

These references are optional. The CPU walkthrough is self-contained.
Choose the resource that matches what you are trying to understand.

| Resource | When it helps |
| --- | --- |
| [uv installation](https://docs.astral.sh/uv/getting-started/installation/) | Install the tool used by the setup commands; includes platform-specific options |
| [W3C RDF primer](https://www.w3.org/TR/rdf11-primer/) | Learn the triple and vocabulary concepts behind knowledge graphs; this project accepts JSON triples rather than requiring an RDF parser |
| [GCR paper](https://arxiv.org/abs/2410.13080) | Understand the upstream graph-constrained reasoning method |
| [Original GCR repository](https://github.com/rmanluo/graph-constrained-reasoning) | Inspect the upstream implementation and its data/model references |
| [Transformers prefix-constrained generation](https://huggingface.co/docs/transformers/v4.57.3/en/internal/generation_utils#transformers.PrefixConstrainedLogitsProcessor) | Understand how a callback supplies permitted next tokens during generation |
| [uv with PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/) | Understand CPU/CUDA package indexes before preparing a GPU environment |
| [pytest invocation guide](https://docs.pytest.org/en/stable/how-to/usage.html) | Run a file, select a test, or inspect the suite |

The Transformers link uses the 4.57 documentation series because the project
currently depends on Transformers 4.x. Use `uv.lock` for installed versions;
do not copy installation commands from a newer major version into this project.
External examples explain their own libraries and may need adaptation to this
repository's graph format and constraint interface.
