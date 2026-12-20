# Astra connection

The default closed-model deployment is `gpt-6.3-astra` at
`https://wenzhan.services.ai.azure.com/openai/v1`, using the Responses API.
The provider, direct clients and new campaign validation share this default.
Qwen configuration is independent.

Set `SCENERSI_B_ASTRA_KEY` in the runtime environment, or supply an existing local
credential file for a one-request connection check.

```bash
python -m scenesmith.scene_expert.astra.check_connection \
  --key-file /path/to/astra.key \
  --receipt tmp/local_only/astra63/connection.json
```

The check sends a public question, disables retries and response storage, and
records the requested deployment, returned model, response ID and token usage.
Only the answer text is retained. Encrypted reasoning state is omitted.

Existing 6.2 receipts and signed campaigns remain historical records. Their
fixed deadlines and source fingerprints are preserved. New experiments need
new plans with the 6.3 deployment, returned model and applicable time window.
