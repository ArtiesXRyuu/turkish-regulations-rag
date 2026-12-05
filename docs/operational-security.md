# Local UI operational security

The approved scope is a single local user and the approved synthetic fixture registry. The app does not process uploads, user-supplied paths, document URLs, alternate corpora or externally supplied model descriptors. The ASGI route allowlist denies the Gradio upload, file, remote proxy, monitoring, history, public prediction, MCP and admin surfaces before their handlers. An empty file allowlist and explicit blocklist provide defense in depth. The approved document ingestion workflow remains a separate CLI.

The host and browser origin must match a loopback host and configured port. Request data is bounded before Gradio by exact event shape, body size, body-read deadline and valid Turkish question limits. The single browser action cannot specify local resource paths. Citations preserve their trusted registry metadata and are rendered using HTML escaping. Synthetic citations display no external link. HTTPS output links require a canonical trusted host, no credentials, no query or fragment and no encoded control or ambiguous path sequences.

Public sharing, Gradio analytics, FastAPI telemetry, monitoring and Gradio run history are disabled explicitly. The server scrubs Gradio environment overrides, enforces offline model flags and denies non-loopback Python socket calls in the dedicated UI process. The worker retains the original verified local model and credential scrubbing policy. The browser content policy restricts network and asset destinations to the same origin. The pinned Gradio client requires inline script and expression evaluation for the tested event and component behavior. Dynamic user text stays in plain-text components and citation data is escaped before HTML construction.

Default logs are bounded to readiness, status codes and timings. Access logs, telemetry, run history and application content logs are disabled. The health endpoint reports minimal state. Clearing the UI removes displayed values; runtime memory is managed by the process and browser. Observed tests use harmless sentinels, separate tabs and a bounded local queue.

Application route and Python network controls do not constitute OS-level isolation. Native process filesystem permissions and the historical Hugging Face token revocation remain open. Broader package review, attack resistance and historical optional pretrained regression are deferred to the planned scope. The application uses synthetic sources, so coverage and prototype performance remain distinct from legal reliability.

[Official Gradio file access](https://www.gradio.app/guides/file-access) · [Environment settings](https://www.gradio.app/guides/environment-variables) · [Share behavior](https://www.gradio.app/guides/understanding-gradio-share-links)

## Optional Linux worker network policy

PART 09 provides a fail-closed network-denial profile for the generation worker. Keep the UI bound to loopback and see [runtime isolation](runtime-isolation.md) for enforced scope and the filesystem limitation.
