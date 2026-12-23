# Causilo Explainer

- Keep the public path short. Start with `Explainer(model, X_train, y_train)`
  or `Explainer(fitted_model)`, then `.explain(X)`. Support Causilo
  classification and regression. Keep SDK interaction in `explainer.py`.
- Preserve the original prediction and class order. Separate input edits
  at fixed context from context subset fits. Never refit the caller's model.
- Run the locked checks in [CONTRIBUTING.md](CONTRIBUTING.md). Cover public
  behavior, failure recovery and the installed wheel. Keep ordinary CI
  independent of checkpoints and accelerators.
- Keep examples small, reproducible and in English. Use synthetic data.
  Do not commit model weights, personal data or generated dashboards.
