# Security Policy

## Supported Versions

The following versions of Rustral Network are currently being supported with security updates:

| Version | Supported |
| ------- | --------- |
| 0.1.x   | ✅        |

## Reporting a Vulnerability

We take the security of Rustral Network seriously. If you find a security vulnerability, please do **not** report it via a public issue or pull request.

Instead, please use GitHub's **"Report a vulnerability"** private advisory form located on the repository's **Security** tab.

Please include the version (`rustral --version`), the command or request that triggers the problem, and, if possible, a minimal input file.

## Security Considerations

### Network Exposure

The `rustral serve` command binds to a network port (defaulting to `127.0.0.1`). It provides **no authentication** or encryption.
- **Must not** be exposed directly to untrusted networks.
- Always use a reverse proxy (e.g., Nginx, Apache) with proper authentication and TLS if remote access is required.

### In Scope

Vulnerabilities in the following areas are considered in scope:
- HTTP request handling in `rustral serve`.
- Parsing and loading of untrusted files, including checkpoints (`.safetensors`, `.pth`), tokenizer configs, and datasets.
- Path handling and potential directory traversal in CLI commands.
- Memory-safety bugs, including any in the `unsafe` blocks used for CUDA kernel launches (`crates/rustral-model/src/fused/`).

### Out of Scope

- Vulnerabilities in third-party dependencies (these should be reported to the respective maintainers).
- Attacks requiring physical access to the machine.
- Vulnerabilities in the underlying operating system, hardware, or GPU drivers.
- Denial of Service (DoS) attacks that simply exhaust system resources (CPU, VRAM, RAM) through normal model execution.
