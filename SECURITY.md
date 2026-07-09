# Security Policy

## Secrets

Do not commit API keys, endpoint credentials, generated `.env` files, or private
deployment artifacts. The app accepts OpenAI-compatible API keys at runtime and
stores them only in server memory.

If a key was committed accidentally, rotate it immediately and rewrite the public
Git history before publishing a repository.

## Reporting a vulnerability

Please report vulnerabilities privately to the repository maintainers. Include:

- affected commit or release,
- reproduction steps,
- expected impact,
- suggested mitigation, if known.

Avoid posting exploitable details in public issues until a fix is available.
