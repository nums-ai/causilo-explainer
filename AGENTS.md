# Causilo Explainer

- Keep the public path short. Start with `Explainer(fitted_model)` and
  `.analyze(X)`. Supply `context=(X_train, y_train)` for row effects.
  Preserve the positional training API and `.explain(X)`. Support Causilo
  classification and regression. Keep SDK interaction in `explainer.py`.
- Preserve the original prediction and class order. Separate input edits
  at fixed context from context subset fits. Never refit the caller's model.
- Run the locked checks in [CONTRIBUTING.md](CONTRIBUTING.md). Cover public
  behavior, failure recovery and the installed wheel. Keep ordinary CI
  independent of checkpoints and accelerators.
- Keep examples reproducible and in English. Use synthetic quickstarts and
  test fixtures. Pin and credit public data sources and review exports.
  Do not commit model weights, personal data or generated dashboards.
