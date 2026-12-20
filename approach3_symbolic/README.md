# Symbolic TypeOracle implementation

This directory contains the implementation behind the public import:

```python
from dca_trie import TypeOracle
```

Start with [Getting started](../docs/GETTING_STARTED.md) for a runnable example
and input format. See [Code guide](../docs/CODE_GUIDE.md) for API methods and
[Limitations](../docs/LIMITATIONS.md) for missing evidence and question-pattern behavior.

`type_oracle.py` extracts entity types, loads independent relation ranges,
and evaluates range and terminal-type checks. The oracle uses the standard
library and does not load a language model. `ontology_reasoner.py` and
`intent_parser.py` contain additional experimental helpers; they are not
required by the CPU example.

The directory name is retained for existing research imports. Type
compatibility is not a guarantee of relevance or answer correctness.
