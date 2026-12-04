# Local UI troubleshooting

| Symptom | Local diagnostic |
|---|---|
| The server cannot start | Verify the pinned optional lock with `pip check`, confirm the editable version and select an available loopback port. |
| Index or model unavailable | Inspect `/healthz`. Verify the approved synthetic corpus, compatible CPU libraries and the published BERT and Qwen3 descriptors. |
| An undated fixture produces an abstention | Use the explicit synthetic demonstration flag for documented examples. Current and dated questions still enforce effective-status restrictions. |
| The model times out or readiness becomes degraded | Stop the application and start it again after checking available CPU and memory. The process deadline discards the affected worker. |
| The queue is full | Wait until the active question completes before sending another request. |
| A source citation has incomplete metadata | The card shows only the trusted projected location and version. Unknown values are displayed as `Belirtilmemiş`. |
| The browser cannot access the remote Cloud loopback interface | Use authorized in-environment Chromium or the local HTTP test commands. Preserve loopback-only binding. |

The serving process suppresses raw exception details in browser responses. Inspect the bounded operational status and timings. Do not include raw questions, model prompts, private paths or token values in troubleshooting reports.
