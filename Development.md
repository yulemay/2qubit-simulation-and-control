# Development workflow

1. Create a branch from `main`.
2. Make one logically coherent change.
3. Add or update tests.
4. Run:

```bash
pytest
python -m compileall src python tests
```

5. Open a pull request describing the numerical or software change.

## Research-code expectations

- Do not silently change Hamiltonian parameters.
- Keep Gaussian and Hanning conventions documented.
- Record changes to the response-vector schema.
- Do not commit generated datasets or trained model binaries.
- Add validation when preprocessing is changed.
- Verify exported controller pulses independently before reporting physical performance.
