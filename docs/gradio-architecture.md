# Gradio application architecture

The optional UI shares `AnswerService` with the existing offline `answer` CLI. The service initializes the approved index once and owns one persistent generation worker. `GroundedQA` continues to decide retrieval, evidence eligibility, citation validity, claim support and abstention. Gradio renders the completed response as plain text and builds escaped source cards exclusively from validated citations and the corresponding index rows.

## Serving and lifetime

Gradio 6.33.0 Blocks is mounted using its documented ASGI integration. Uvicorn receives a pre-bound `127.0.0.1` socket. The Blocks sharing setting remains false and the mount workflow does not invoke share-link creation. A separate ASGI boundary admits the browser assets, one bounded queue action, its event stream, the session heartbeat and read-only health. The FastAPI parent and mounted application disable native telemetry, monitoring, OpenAPI and browser run history. The application initialises the FastAPI lifespan after startup and releases the model worker, temporary directory and socket during shutdown.

Click and keyboard dispatch use the same private queued action. Admission is serialized with the framework's queue limit of two waiting requests. One active call may use the persistent worker. The UI clears prior answer and citation content on dispatch, shows a progress label, and renders text only after verification. Source activation and model install operations are unavailable to browser events.

The transport accepts up to 8 KiB of question JSON and at most five seconds to read it. The inherited process deadline for generation is 35 seconds, with a separate 45-second model initialization deadline. With one running and two waiting, the generation components can account for up to 105 seconds for the last accepted request. Retrieval, validation and rendering add overhead. The request budget is an operational bound for generation and body reading, with cooperative timing and measured overhead for other stages. There is no browser cancel control.

## Presentation

The interface uses a system font and local Gradio assets with light neutral surfaces and a forest-green research header. It displays one current answer per tab, the synthetic-data notice, the exact supported excerpts, and a readiness panel populated from the live approved index. Synthetic fixture titles retain their registry identities. The presentation uses no hidden reasoning or raw model output. Browser state does not change the configured model, index, citation policy or source filters.

[Official Gradio Blocks](https://www.gradio.app/docs/gradio/blocks) · [Official mount API](https://www.gradio.app/docs/gradio/mount_gradio_app) · [Official queue guide](https://www.gradio.app/guides/queuing)
