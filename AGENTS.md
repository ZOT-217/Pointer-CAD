# Repository Guidelines

## Knowledge Vault

- Project: `pointer-cad`
- Vault: `/Users/wyyyy/Documents/Obsidian Vault`
- Project index: `/Users/wyyyy/Documents/Obsidian Vault/projects/pointer-cad.md`
- Use the `consult-vault` workflow when the task involves research background, paper context, historical decisions, idea generation, or complex debugging.
- Read the project index first, then relevant Knowledge Notes or Reference Notes. Open Fulltext Derivatives only when evidence or citation details are needed.

## Training logs

- Persist every training invocation's complete stdout/stderr in its corresponding output directory on shared AFS, including startup checks and failure tracebacks.
- Use separate log paths for each invocation/resume; retain existing logs and preserve the trainer's exit code and signal handling. Keep structured metrics alongside console logs.
