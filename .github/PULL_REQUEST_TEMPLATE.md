## Summary

<!-- What does this PR change and why? -->

## Checklist

Run from the repository root:

- [ ] `cargo build --workspace`
- [ ] `cargo test --workspace`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo fmt --all`

## Numerical parity

- [ ] Golden fixtures in `fixtures/` are unchanged
- [ ] Fixtures changed, and the reason is explained below

## CUDA tested

- [ ] Yes (GPU and CUDA version: )
- [ ] No
- [ ] Not applicable

## Clean-room

- [ ] No upstream Python source was copied; code is re-implemented in Rust
