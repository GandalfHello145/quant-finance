# Contributing

Contributions are welcome when they preserve the project's mathematical, temporal, and
reproducibility contracts.

## Development setup

```bash
git clone https://github.com/GandalfHello145/quant-finance.git
cd quant-finance
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pre-commit install
```

## Before opening a pull request

```bash
ruff format src tests examples scripts
ruff check src tests examples scripts
mypy src/qf_lab
pytest --cov=qf_lab
python scripts/check_markdown_math.py
qflab demo --config configs/demo.yaml
```

If C++ code changed:

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --parallel
ctest --test-dir cpp/build --output-on-failure
```

## Requirements for numerical changes

A pull request that adds or changes an estimator should include:

- a mathematical definition and sign/unit convention;
- input and boundary validation;
- a hand-computed or analytic test;
- a numerical-stability explanation where relevant;
- timing and information assumptions if used in forecasting; and
- a documentation update.

## Markdown mathematics

GitHub and the documentation site share one notation convention:

- write inline mathematics as `$x_t$`;
- write displayed mathematics in a fenced `math` block;
- use `aligned`, `cases`, or matrix environments only inside a display block;
- keep inline formulas on one physical Markdown line; and
- keep inline code spans on one physical Markdown line, using a fenced block for multiline
  literals;
- put literal LaTeX examples in inline or fenced code.

The repository rejects legacy `\(...\)`, `\[...\]`, and multiline `$$` blocks because their
rendering differs between GitHub surfaces and MkDocs. The single-line code-span rule is an
intentionally stricter repository convention that makes delimiter checks deterministic. Run
`python scripts/check_markdown_math.py` before opening a pull request.

Simulation functions must accept a seed or explicit random generator. Network access must
remain optional and absent from core unit tests.

## Temporal safety

Do not introduce random splitting, centered rolling windows, backward filling, global
preprocessing, same-bar signal execution, or test-period hyperparameter selection. A feature
change should include a prefix-invariance test.

## Commit and pull-request style

Keep commits focused and use descriptive imperative messages. Explain:

1. what changed;
2. why it changed;
3. mathematical or temporal assumptions;
4. validation performed; and
5. limitations that remain.

Generated artifacts and downloaded market data should not be committed unless they are small,
licensed, deterministic fixtures required by a test.
